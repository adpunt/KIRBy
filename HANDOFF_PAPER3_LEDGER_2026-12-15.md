# Handoff: getting Paper 3 running on the experiments ledger (2026-12-15)

Written for the next chat. Adelaide's words are quoted. Anything not opened this session
says "not checked".

## What she asked the new chat to do, her words, 2026-12-15

> "The new chats focus should be making sure that what's in the noise grid documentation and
> the paper 3 outline is reflected in the code and the experiments ledger, that the
> experiments running in the ledger actually work and I'm not wasting precious queue spots,
> that I'm getting reasonable results, and that it's taking in to account queues/partitions.
> I don't trust that if I ran it right now it would give me anywhere near the right results.
> Make sure the ledger queue is organized so that the cutoff for looking at noise results is
> applied."

And, earlier in the same message:

> "I need to investigate this, I'll need commands for the servver / and I need to go over the
> differences properly, then I need to get the experiment ledger running for paper 3 / And for
> the love of god, please remember to help me use a script like where_to_submit."

> "May I reiterate, paper 3 outline is what I want to publish. The experiments ledger is the
> framework in charge of getting all of the results in that paper 3 outline needs. It also
> handles paper 2 but that's out of scope for you."

> "The outline is closer to the source of truth than the code."

So: `PAPER_3_OUTLINE.md` wins over `tests/experiments/papers/plan.py` wherever they disagree,
and a disagreement is reported to her rather than fixed silently.

## The ledger, and where it is

`tests/experiments/papers/` (`plan.py`, `ledger.py`, `worker.py`), subclassing
`tests/experiments/orchestrate/ledger.py`. This is the live one. `tests/slurm_scripts/runbook/PAPERS.md`
line 10 says the older experiments ledger, run_2026_10_06, "is no longer run".

The live run, from `tests/results/CURRENT_PAPERS` on the server, 2026-12-15:

    /data/stat-ecr/scat9264/papers/run_2026_11_03

39 dataset rows. 28 carry Paper 3 units; the other 11 are Paper 2 only and show `0/0` in the
paper3 column of the progress table. Representations are built on all 39.

Her settings file, read 2026-12-15:

| key | value | consequence |
|---|---|---|
| `experiments_search` | `null` | every paper2, paper3 and paper3_noise_rest unit is held |
| `open.search_pruned` | `true` | running |
| `open.search_fast` | `true` | running |
| `open.search_full` | `true` | running |
| `open.paper2` | `false` | held |
| `open.paper3` | `false` | held |

Search folds finished, out of 5 per dataset, from her progress table of 2026-12-15:
`search_pruned` is at 5 of 5 on 13 datasets, `search_fast` on 14, `search_full` on 13. The
rest are at 0, 1, 2 or 3 folds. So whichever search she names, Paper 3 waits on that search's
5 folds for that dataset.

**The one decision Paper 3 waits on.** `experiments_search`: `pruned`, `fast` or `full`. Her
runbook calls this the Step 3 gate. Nothing in the paper3 step can start until it is set. The
new chat's first job is to give her the numbers that separate the three, not to choose.

## Done on 2026-12-15, already on the server

`python tests/experiments/papers/ledger.py extend --all` ran and added the new
`paper3_noise_rest` step to every row: 39 units on most small-molecule rows, 35 on most
antibody rows. It changed no setting and no finished unit.

**Do not run `replan`.** It rewrites `RUN_SETTINGS.json` from `default_settings`, which closes
every step past reps and clears `experiments_search`. `extend --all` is the command that adds
new steps. (`ledger.py` lines 402-417 and 637-651.)

## Committed 2026-12-14, commit 2bce829a

**The fold-0 queue shift.** Her words: "after 1 fold run of the noise grid its paused and I
have to make additional cuts", and "you don't need a formal pause, just after fold 0 the queue
gets shifted".

- In the paper3 step, the noise grid units (n43 to n47) run fold 0 only, into `noise/`.
  `worker.py` sets `KIRBY_NOISE_ONLY_FOLDS=0` for them.
- Folds 1 to 4 of the same units are the `paper3_noise_rest` step, into `noise_rest/`, with
  `ONLY_FOLDS=1,2,3,4`.
- That step is not gated. `ledger.py` `hold_reason` holds it while `front_of_queue_left()` is
  True, which is whenever any dataset has any other unit a job could start. So those folds sit
  at the back of the queue with nothing to open.
- `tests/test_papers_ledger.py::test_noise_grid_pauses_after_fold_0` covers it. 23 tests pass.
  The 9 meta-learner tests segfault in LightGBM locally, before and after the change.

**Her cutoff for reading the noise results**, recorded in `PAPERS.md` and
`NOISE_GRID_CUT_WALKTHROUGH.md`: at about 60% of fold-0 results ("maybe when 60% of the
results are in for fold 0 we make the decisions"), with fold 0 in on the four datasets of the
similarity comparison ("sure I like this", 2026-12-14). Her last instruction asks the new chat
to make sure the queue actually delivers that. **Not checked: whether anything measures the
60%, or reports it.** There is no command today that prints "fold 0 is x% in". That is work
the new chat has to do.

**conformal_bh is cut.** Her words: "sure cut them all". `CONFORMAL_FLAG_SETTINGS = ()` in
`tests/experiments/noise/n44_detect_and_clean.py`, and it is out of `FLAG_DETECTORS` in
`tests/experiments/cliffs/cliff_aware_cleanup.py`. Reason: the random calibration set holds
noisy molecules, so Benjamini-Hochberg needs about 80, 40 or 20 molecules scoring above every
calibration molecule at a 20% calibration share. Its scores equalled the untreated scores on
caco2, herg_ki, logd and qm9. **Open: n45 still grades it.** She has not said whether it leaves
n45 too.

## Item 1, decided 2026-12-16: every search runs pruned

Her sentence: "yea I need pruned".

What to set. `experiments_search` in `RUN_SETTINGS.json` becomes `pruned`, so the Paper 2 and
Paper 3 steps read the `<cache_dir>_pruned` store. The searches that run inside the two noise
experiments -- the clean-versus-noisy hybrid experiment and the clean-before-search experiment
-- also run the complete space with the calibrated pruning schedule. Today they run neither
switch, so `search_space_mode()` falls back to `'decided'`, which is the per-dataset grid in
`decided_grid.json` with pruning off. Her words on that fallback, 2026-12-15: "well this was a
quick patch for the thesis NOT the papers". The two switches are `KIRBY_SEARCH_SPACE=full` and
`KIRBY_SEARCH_PRUNING=calibrated`, and only the search steps set them today, so the noise steps
need them set as well.

What decided it, measured on fold 0 of `run_2026_11_03`, 15 datasets that had finished all
three searches, two downstream models and eight budgets each:

- Pruned returns full's own winning configuration -- same importance method, allocation method,
  internal evaluator and representation count -- in 222 of the 240 cells, for 52 to 98 per cent
  of full's compute.
- Pruned keeps the whole gain over the best single representation in 26 of 30 dataset and
  downstream-model pairs.
- Fast costs 4 to 14 per cent of full but carries one importance method of three
  (`lightgbm_gain`) and two representation counts of four, so its winner differs from full's in
  almost every cell. On three pairs its best hybrid scores below one representation used alone.

The numbers themselves are in `PAPER_2_OUTLINE.md`, in the Methods bullet that justifies the
search space.

### The table in PAPER_2_OUTLINE.md is provisional and must be rebuilt

Every number in that table was read out of the papers run while it was still going: fold 0
only, and only the datasets that had finished all three searches by 2026-12-15. It is there to
show the shape of the comparison. The paper's table is rebuilt from the finished run, over all
five folds and every dataset, and no number in it is quoted until that happens.

Rebuilding it needs three reads of the finished run, all of which exist as commands in the
2026-12-16 chat: per-unit hours from `<run>/ledger.json`; per-configuration compute and best
score from `<cache>_<search>/result_db/<dataset>__ocv5f<fold>s42.db`, table `results`, column
`time_seconds` and `score_mean`; and the best single representation from
`<cache>_<search>/baselines/*.pkl`, payload key `score`.

So all three searches have to keep running on every Paper 2 dataset until the run finishes,
whatever `experiments_search` is set to. Setting it to `pruned` selects which store the
experiments read; it does not stop the fast and full searches, and they must not be stopped,
because the comparison the Methods bullet makes needs all three.

One thing the decision still waits on: how many searches run inside the noise experiments. At
16 searches per arm per fold, pruned is roughly 280 hours per dataset against fast's 29.

## Experiments that span several datasets: copy the thesis ledger (decided 2026-12-16)

Her words: "the thesis ledger is old - I have since changed the code. The results aren't to be
published BUT The ledger itself, to my knowledge, worked quite well ... But the structure of the
ledger sohuld be roughly copied - just running the proper set of expeirments, defined in the
outline."

The thesis ledger is `tests/experiments/orchestrate/plan.py`. It already runs experiments that
read several datasets, through two functions the experiments ledger
(`tests/experiments/papers/plan.py`) does not have:

- `build_cross_rows`. Each row it makes is named for the experiment, not a dataset:
  `cross:s09`, `cross:c03`, `cross:c14`. The row carries `'dataset'` set to the experiment's own
  name, `'datasets'` set to the list it reads, `'priority': 600` so it is claimed after the
  per-dataset rows, and `after=[(d, stage) for d in dss]`, so it waits until every dataset it
  reads has finished that stage.
- `opig_table`. It reads each OPIG script's name, memory class, command and dataset list out of
  `OPIG_JOBS` in `tests/slurm_scripts/submit_everything.sh` and makes one `opig:<name>` row per
  script.

Two more places in the thesis ledger know these rows are not datasets, and both need the same
treatment: `mem_class` and `dataset_info` branch on a name beginning `opig:` or `cross:`, and
`runner.py` sends a `cross` row to `runbook/cross_one.sh` and an `opig` row to
`runbook/opig_one.sh`.

What the experiments ledger has to end up running is her outline's list, not the thesis ledger's.
For Paper 3 that is the nine in the "Experiments to run" section of `PAPER_3_OUTLINE.md`:
`opig_activity_cliff_qsar`, `s01`, `s02`, `s05`, `s08`, `s09`, `s10`,
`opig_moleculeace_cliff_check`, and the hybrid comparison across the ten metrics
(`tests/experiments/cliffs/hybrid_metric_scores.py`). Five have units today: `s01`, `s02`, `s05`,
`s08`, `s10`. The other four get them by this copy. `s09` runs on one dataset at a time in the
thesis ledger's own terms but is a `cross:` row there because it reads every dataset's results.

Her outline also names the two changes `s09` needs before it can read anything: `s04` and `s06`
are not in this paper, so its inputs from them become optional rather than required, and `s02`'s
change of which single representation it reports has to land first.

Her standing rule over all of this, 2026-12-16: "many experiments were cut - if they're not
mentioned in the outline DO NOT run them." Where the code and the outline disagree, the outline is
right.

## The differences between the outline and the code

Found 2026-12-15 by reading `PAPER_3_OUTLINE.md` and `tests/experiments/papers/plan.py`. The
first needs her decision. The next two are probably fine and are written down so the new chat
does not re-find them.

### 1. The two Adams scans. Needs her decision.

`PAPER_3_OUTLINE.md` line 72, in the Paper 3 dataset paragraph: "and the Adams expression and
binding scans (added 2026-11-03)". Line 73 adds that they "use random folds (Adelaide,
2026-11-03), the only random split in either paper", and line 107 repeats the exception.

`plan.py` line 103 puts `flab_expression_adams` and `flab_binding_adams` in `PAPER2_ONLY`, not
in `PAPER3_DATASETS`. The ledger therefore gives them no Paper 3 unit, which is what her
progress table shows: both rows read `0/0` in the paper3 column.

Her rule says the outline wins, so on its face those two datasets need Paper 3 units. **Not
checked**, and worth checking before changing anything: whether the noise grid can run on a
dataset with random folds at all, and whether her 2026-11-03 line meant Paper 2's dataset list
rather than Paper 3's. The git history of `plan.py` does not explain the choice.

Both rows have search folds part-done (2 of 5 pruned, 0 of 5 the others) and 25 to 34 recorded
hours, so adding the units costs their remaining searches plus 40-odd experiment units each.

### 2. The run list names experiments the ledger does not plan. Probably fine.

`PAPER_3_OUTLINE.md` "Experiments to run" (line 408) names: opig_activity_cliff_qsar, s01,
s02, s05, s08, s09, s10, opig_moleculeace_cliff_check, and the ten-metric hybrid comparison.
`plan.py` plans s01, s02, s05, s08, s10 as units, and not the other four. Each has a stated
reason:

- s09 has never run and no folder exists. The outline's own "Needs work" says it needs two
  changes first: s04 and s06 become optional inputs, and s02's change of which single
  representation it pairs has to land before s09 reads it.
- opig_activity_cliff_qsar and opig_moleculeace_cliff_check read several datasets at once, so
  they are not one dataset's unit. `plan.py` marks them "not planned yet" and no job runs
  them. Her runbook lists them under "Not in the ledger".
- the ten-metric hybrid comparison ran on 2026-12-03 to
  `/data/stat-ecr/scat9264/cliff_tbd2_3fold` and `_1fold`, 1,764 and 588 rows, on hERG Ki,
  Caco-2, QM9 and LogD. The outline says its two noise metrics re-run "once the noise
  mitigation method they read is settled", which is downstream of the noise grid.

So four of the nine run-list entries have no ledger unit, and nothing runs them. Whether that
is right is hers to say.

### 3. The ledger plans units the run list does not name. Probably fine.

For herg_ki the ledger plans 42 Paper 3 units: s01, s02, s10, s05, s08; n43 to n47 across her
kinds; n15, n20, n36; and four activity-cliff units (`cliff_sets`, `definition_agreement`,
`error_by_cliff_status`, `cliff_aware_cleanup`). Antibody rows get the same minus the cliff
units (cliff work is small molecules only, her scope statement of 2026-11-04).

The noise and cliff units are not in the outline's run list. They come from
`PAPER_3_NOISE_EXPERIMENTS.md` and her activity-cliff outline of 2026-11-04, which the
outline's "Needs work" section points at. The outline's inventory section carries
`<!-- TODO: same list for the noise experiments, after Paper 2's is settled -->`, so the run
list was never complete for them.

### Still to compare, not done this session

`PAPER_3_NOISE_EXPERIMENTS.md` against the n43-n47 code, item by item. Her instruction names
the noise grid documentation first. What was checked this session is only the dataset list and
the run list. The noise document's own open items, from its text:

- the grid review;
- whether n43 keeps `weighted_hybrid`;
- whether the second-base cut also covers the spaces, which still include `base_2`
  (`similarity_space.GROUP_SPACES`);
- `PAPER_3_NOISE_EXPERIMENTS.md` section "WHAT TO WATCH WHEN THE EXPERIMENTS LEDGER RUNS"
  (her note of 2026-12-04), which names three cliff settings decided and one answered only
  after the run.

`MODEL_INPUTS` became `('base_1', 'hybrid', 'hybrid__general2')` in n44, n45 and n46 on
2026-12-01 ("let's add second hybrid to that list, for everything"). Any n43-n47 result or
checkpoint written before that date has a different input list in its fingerprint and does not
resume. **Not checked: whether any such file is on the server.**

## Server commands

Every command assumes the login block first. `KIRBY_SKIP_INSTALLS=1` stops `setup.sh`
installing packages.

    cd /data/stat-ecr/scat9264/KIRBy
    git pull
    export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh

Read-only, changes nothing:

    cat tests/results/CURRENT_PAPERS
    python tests/experiments/papers/ledger.py progress
    python tests/experiments/papers/ledger.py settings
    python tests/experiments/papers/ledger.py show herg_ki
    python tests/experiments/papers/worker.py --dry-run

`settings` ends in a BrokenPipeError when piped to `head`. Harmless; it prints everything
first.

`show DATASET` is the one that answers "would this unit actually run": it prints each step's
status, each unit, and the hold reason.

### where_to_submit, before any submit

Her standing rule, and `project_where_to_submit_memory_aware_2026_09_02` in memory: run
`--fits <cores> <mem>` before every submit. Read-only, touches no jobs.

    bash tests/slurm_scripts/where_to_submit.sh
    bash tests/slurm_scripts/where_to_submit.sh --fits 8 64G
    bash tests/slurm_scripts/where_to_submit.sh --best-cluster-account

It reports on the login node's cluster only, except `--best-cluster-account`, which prints the
best (cluster, account) pair across arc and htc. Section 3 prints GB per core, which is the
ratio that decides whether a shape can be placed. A ledger job is 8 CPUs and 64G; on arc 64G is
exactly what 8 CPUs come with, so it does not slow the start.

`tests/slurm_scripts/submit_papers_workers.sh` lines 14-15 say to read `--fits` first and to
pass `--account=` the higher fair share from section 2. **`queue_ledgers.py` does not call
`where_to_submit.sh` at all** (grepped 2026-12-15). So the fits check is a separate step today.
Wiring it in may be worth proposing to her.

### Queueing jobs

Her runbook `tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md` queues with:

    python3 tests/slurm_scripts/queue_ledgers.py check          # read-only: start times, closed steps
    python3 tests/slurm_scripts/queue_ledgers.py estimate        # read-only: jobs needed per step
    python3 tests/slurm_scripts/queue_ledgers.py submit 20
    python3 tests/slurm_scripts/queue_ledgers.py submit 60 --long

`check` and `estimate` change nothing and submit nothing. `submit` uses sbatch.

**Who runs the sbatch line.** Her standing rule for this work was "No sbatch, no rm" and
"Server work is one `srun ... --pty /bin/bash` line". `queue_ledgers.py submit` is how her own
runbook queues jobs, and on 2026-12-15 she said she wanted "server jobs queued, not
interactive sessions". The earlier chat read the no-sbatch rule as covering this and offered
her an srun session instead, which she rejected. **Ask her which applies rather than choosing.**
In auto mode, `Bash(sbatch:*)` is blocked unless she asks for that specific action.

Every htc job and srun carries `--exclude=htc-g011`: on that node jobs are stopped and
restarted about every four hours, and two antibody datasets' searches never finished in 36
hours there. `queue_ledgers.py` and `submit_papers_workers.sh` add the flag on htc. An srun
line must carry it by hand.

### Opening Paper 3, when she decides

The blocks are in `RUN_BOTH_LEDGERS.md` under "Papers 2 and 3 only: open the next steps". Paper
3 needs both `experiments_search` set and `open.paper3` true. Opening does not need a restart:
running jobs see it at their next claim.

### Checking a unit really works before spending queue spots

Her words, 2026-12-15: "that the experiments running in the ledger actually work and I'm not
wasting precious queue spots". Two tools exist:

    python tests/experiments/papers/worker.py --dataset herg_ki --unit n44__gaussian
    python tests/slurm_scripts/see_every_kind.py paper2 --dataset herg_ki --search fast

`see_every_kind.py` runs one unit of every kind with a 10-minute box, 4 at a time, and records
nothing in the ledger. **Not checked: whether it has a paper3 mode.** Her runbook documents
`screen`, `searches` and `paper2` only. If it has no paper3 mode, that is probably the first
thing the new chat should build, because it is exactly the "does it run" check she wants, and
her rule is that a crash check is time-boxed at normal settings and never shrunk.

## Standing rules, verbatim where they matter

- "Nothing is written into documentation until I say I am OK with it."
- "Nothing is run or computed for a step I have not approved."
- "Never open patient data (tcga, annitia, nhanes). Never touch Connectome."
- "Never ssh. Server work is one `srun ... --pty /bin/bash` line, then plain commands. No
  sbatch, no rm. Before asking for a server session, say what it is for and how long it takes."
- "Never open vim or any editor or pager."
- "Commit only when I ask."
- "Score pairs, never tallies. No significance tests."
- Cutting an axis, arm, budget or dataset needs a stated reason: degenerate, broken, or
  undefined. A theory about why something will lose is not a reason.
- No checker agents policing wording. Her words, 2026-12-10: "Make sure this NEVER happens
  again. this is a waste of tokens".
- `VOCABULARY.md` before every reply, document or code comment about Papers 2 and 3.

## What went wrong in the chat that wrote this, so it is not repeated

1. Told her to run `replan`. It would have closed every step and cleared
   `experiments_search`. The right command was `extend --all`. Said before reading the code.
2. Offered to hold 11 datasets on the `future_work` list to "keep only Paper 3 running". Those
   datasets have no Paper 3 units, so there was nothing to hold. Said before reading the
   progress table.
3. Took her phrase "the small molecule datasets" literally and proposed cutting the 14
   antibody datasets out of a paper whose outline covers both.
4. Offered an interactive srun session when she wanted queued jobs.

All four are the same failure: answering before opening the file. Open `plan.py`,
`ledger.py` and the outline before describing what any of them does.

## Uncommitted work in the tree, other people's, do not commit

`AC_GRID_TEST_PLAN.md`, `VOCABULARY.md`, `scratchpad/paper3_grid_counts/count_paper3.py`,
`src/kirby/find_best_hybrid.py`, `tests/experiments/_shared.py`,
`tests/experiments/dataset_policy.py`, `PRETRAINING_ON_HYBRID_INPUT_2026-12-09.md`,
`S_AND_T_IMPLEMENTATION/`. The search code reads `find_best_hybrid.py`.
