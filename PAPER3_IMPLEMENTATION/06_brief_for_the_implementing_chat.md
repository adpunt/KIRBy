# Prompt for the chat that implements the Paper 3 outline, the cliff work and the noise grid changes

Paste everything inside the fence below into a new Claude Code chat in `~/repos/KIRBy`.

```text
Use a workflow for this. This is a software engineering task in an existing Python repository.
KIRBy is a library that chooses which features of a tabular dataset a model should use. Paper 3
is a methods paper about label noise: can rows with suspect labels be found, does acting on them
improve the held-out score, and does either answer change with the feature space. Everything
below is code to write, settings to wire up, tests to run and bugs to fix in that repository.

You are implementing the Paper 3 outline, the cliff work and the noise grid changes.
Her words, 2026-12-16, naming that scope: "paper 3 outline / AC stuff / noise grid changes /
that was all you / THATS WHAT NEEDS TO BE IMPLEMENTED".

Your scope: implement, smoke-test and fix bugs. You design nothing and you choose no setting.

Her stake, her words: "I will not sleep until the noise grid is up and running in the expeirments
ledger". After you finish she queues the Paper 3 experiments in the experiments ledger. You do
not run or design those experiments.

## How to treat a decision

- Implement each decision exactly as written. Do not reopen it or ask her to confirm it because
  you would have chosen differently.
- If something looks undecided, assume you have missed the decision. Search this brief, then 02,
  00, 04 and 03, before concluding that it is missing.
- If two documents disagree, the later dated line in 02 wins, and `PAPER_3_OUTLINE.md` wins over
  both. Her sentence, 2026-12-16: "HOW MANY TIMES MUST I SAY THE OUTLINE IS THE SOURCE OF TRUTH
  IN MOST CASES". That is not a question for her.
- An open setting enters the code as a named input with no default, and a run covers every value
  she listed. Never pick one, never compute a count at one value, never write a next step that
  only exists at one value.
- Decide yourself anything that cannot change a score: code structure, names inside the code,
  package versions, tests, debugging, how a bug is fixed. Write it in 07_progress.md and move on.
- Come to her only when building shows a real problem that changes a score and that you cannot
  settle from those files: a setting in none of them; a decision that cannot work as written,
  shown by an error or a number; two decisions that cannot both be followed with no later dated
  line.
- Then send one short message: what the problem is in plain words, what it affects, the candidate
  values with their numbers and units, and one recommendation. Her answer goes into 07_progress.md
  with the date, so it is never asked twice.
- Never send her a list of open issues, possible concerns, or things to consider later. A problem
  you can fix gets fixed. One that changes nothing goes in 07_progress.md.
- While waiting for an answer, continue with everything that does not depend on it. Send several
  such questions together.
- Never cut an axis, dataset, condition, level or budget for compute. A cut needs a stated
  reason: degenerate, broken, or undefined.

## What is done when you are done

Her words, 2026-12-16: "When it's done, and by done I mean local smoke tests + server smoke
tests / I SHOULD NOT HAVE TO TOUCH ANY CODE FOR PAPER 3 AGAIN / I SHOULD BE ABLE TO QUEUE UP JOBS
FOR THE EXPERIMENTS LEDGER / AND EVERY SINGLE RESULT FOR PAPER 3 WILL BE THERE".

So the finish line is: every piece of work the Paper 3 outline asks for is planned by the
experiments ledger, runs without crashing, and stores its result. She types the ledger's submit
command and nothing else. If an item in this brief is not implemented, she has to open the code
again, and the job is not done.

## How the reading works

The reading is real and it gets done. What is banned is reading the same files over and over with
nothing written in between. Her words, 2026-12-16, about a chat that did that: "The same files got
read about twenty times across twenty-three agents... No where did I tell you do dedicate 23 agents
to reading every line FOR NO REASON".

**This chat reads these three in full, once, before it starts the workflow.** They are about 1,600
lines together.

- `PAPER_3_OUTLINE.md` — the source of truth for what runs. Copied into 00 as well.
- PAPER3_IMPLEMENTATION/02_her_decisions.md — every decision with her quote.
- PAPER3_IMPLEMENTATION/03_repo_state.md — what the code does today, per file.

Plus /Users/apunt/repos/KIRBy/CLAUDE.md and VOCABULARY.md, which load anyway.

**Every other file is read by exactly one agent: the one that writes the code touching it.** That
agent reads its own items' text from this brief, the entries in 03 for the files those items name,
and then those files themselves, in full. That is how all the relevant code gets read — once each,
by the agent that is about to change it.

- One file, one owner. Two agents never read the same source file. If an item needs a file another
  agent owns, it says so and the two items go to the same agent.
- The chat does not re-read a file an agent already reported on. 07_progress.md holds those facts.
- These documents are read only when an item sends you to them, and then only the part it names:
  00, 01, 04, `PAPER_3_NOISE_EXPERIMENTS.md`, `AC_GRID_TEST_PLAN.md`,
  `NOISE_GRID_CUT_WALKTHROUGH.md`, `HANDOFF_PAPER3_LEDGER_2026-12-15.md`,
  `OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md`. Everything they settle is already quoted in
  the items below.

Never edit 00 or 01. She approved editing src/kirby for this work, including bug fixes.

## One chat, start to finish

- Do all of it in this chat: the reading, then the code one item at a time, then the smoke tests
  and debugging, then the server smoke lines. Do not shorten any part.
- Do not stop between sections and do not ask her whether to continue. The first time you need
  her is to run the server smoke lines in section G.
- This is a massive workflow run from this one chat. Use the Workflow tool and agents for it. Her
  words, 2026-12-15: "I do want agents - that's the whole point. I don't need separate chats
  interacting with you to do it". This chat directs the work, keeps the decisions, and is the only
  one that talks to her.
- Spend tokens freely. Her words, 2026-12-16: "It will create a giant workflow that is not scared
  of using tokens when necessary". Size the workflow to finish every section, not to stay small.
  Run as many agents in parallel as the work allows.
- ⛔ **No agent whose only output is a report.** The previous chat read every document, ran five
  read-only agents, wrote a report, and implemented zero items; another spread the same files over
  twenty-three agents. Every agent reads the files its own items touch and then writes the code for
  those items. Reading and writing are the same agent's job, never separate agents.
- Order of the workflow:
  1. Agents start, one section each, in parallel. Each agent is given its own items' text copied
     out of this brief. It reads the files those items name, in full, then writes the code. It does
     not open files outside its items, and it does not summarize what it read for anyone else.
  2. Before changing a file, the agent changing it records what that code prints today on one
     small dataset, so the nothing-else-changed check in section G has something to compare with.
  3. Sections A to F in parallel, except where an item says it depends on another. Within a
     section, items in order.
  4. After an item is written, the agent that wrote it runs the code it touched. If the item has a
     smoke test, that test is the check. Code is not compared against this brief by a separate
     agent; it is run.
  5. Local smoke tests over everything (G), debug until they pass, then the server smoke lines (G).
- Agents that edit the same file never run at the same time.
- ⛔ **Nothing long runs locally.** A local run is a crash check: normal settings, time-boxed to a
  few minutes, and if it is still going it is killed and recorded as slow with the reason. Never
  start a local job that takes hours — that work goes in the server smoke lines in section G. A
  previous chat started an 11-hour local job that belonged on the server.
- Every agent is given the exact decision text for its item, copied from this brief, and told to
  choose no setting itself. Agents check code, never wording. Never run an agent that polices
  wording: her words, 2026-12-10, "Make sure this NEVER happens again. this is a waste of tokens".
- When this chat gets long its earlier part is summarized automatically and the work continues.
  That is not a reason to stop or to ask for a new chat.
- Keep PAPER3_IMPLEMENTATION/07_progress.md for yourself. Every item as not started, in progress
  or done; the files changed; the facts the code needs; what failed; the next step.
- After a summary, re-read this brief, 07_progress.md and the parts of 00, 02 and 03 for the item
  you are on, before writing more code. Never implement a decision from memory of it.
- Done means the code was run and checked against this brief, not only written.

---

# SECTION A. What has to be true before any Paper 3 work can start

## A1. The search settings

Her words, 2026-12-16: "yea I need pruned". So `experiments_search` is `pruned`, and the searches
that run inside the noise experiments run the complete space with the calibrated pruning schedule
as well, in place of today's fallback to the per-dataset record in `decided_grid.json` with
pruning off.

Today the three searches `pruned`, `fast` and `full` are set per piece of ledger work from
`RUN_SETTINGS.json` through `KIRBY_SEARCH_SPACE` and `KIRBY_SEARCH_PRUNING`. Inside the noise
experiments neither variable is set, so `search_space_mode()` returns `'decided'`. Her words on
that fallback: "well this was a quick patch for the thesis NOT the papers".

Build: the noise experiments take the search step the same way every other piece of ledger work
does, and it is a named input with no default. Which step each piece runs at stays hers in
`RUN_SETTINGS.json`. Never call `replan`, which rewrites that file.

Open, and in the one message of section G: her count for the searches inside the noise
experiments. At 16 searches per configuration per fold, pruned is roughly 280 hours per dataset
against fast's 29.

## A2. How jobs reach the queue

Her words, 2026-12-16: "rely mainly on sbatch, but if I want to manually speed things up i'll use
srun", and "there is no rule this or the other. In previous chats I may have said 'this is not for
srun' but I meant that specific task." So `queue_ledgers.py submit` is the normal route and srun
sessions are hers to add on top. Both run the same `ledgers_worker.sh` and record into the same
`ledger.json`.

What she wants it to achieve, her words: "Failproof way to get all my results in, with as many
sbatches and sruns as I can manage", with jobs queued continuously — "once the expeirmental ledger
is ready to go, I'm just going to continuosuly add jobs to it, I want to be able to have lots of
jobs queued up so it'll just keep going through it" — and "If something fails, then the ledger
moves the worker onto the next thing".

The wall time is work, not a question. `queue_ledgers.py` asks only three shapes per cluster
today: `medium,long` at 47:59:00 and 23:59:00, and `short` at 11:59:00, taking the full wall
unless a shorter one starts more than 6 hours sooner (`PREFER_LONG_H`). Her words: "48 hours is
not necessary either, you need to do more research into long partition and queue times. Don't
limit yourself here. Be aware the longer the time request, the longer the queue, but that level of
compute might come in handy." The Oxford ARC user guide gives the long partition a default limit
of one day and says a longer `--time` must be set explicitly, and publishes no maximum for short,
medium or long, so read the ceiling off the clusters themselves and widen the shapes to what they
allow. She runs every server command; you never ssh.

## A3. The crash check

Her words, 2026-12-16: "its a good thing to build and have me run manually, but it doesn't need to
be formally queued." So `see_every_kind.py` gains a `paper3` word beside `screen`, `searches` and
`paper2`, she runs it by hand before Paper 3 work is queued, and it is no step in the ledger.
`cmd_paper2` runs complexity and similarity only, so noise and cliffs have never been started by
that tool; on `herg_ki` those two are 39 of that dataset's 44 planned Paper 3 pieces of work.

## A4. Thirty datasets, not twenty-eight

Her words, 2026-12-15: "why would you limit it to small row only? And can you see the list of
the datasets? The outline is closer to the source of truth than the code - and I'm worried this
isn't the only discrepency." So `flab_expression_adams` and `flab_binding_adams` move out of
`PAPER2_ONLY` into `PAPER3_DATASETS` in `tests/experiments/papers/plan.py`. `paper_units(3, ds)`
already returns 44 pieces of work for each, so only the dataset tuple changes. The two Adams scans
use random folds, the only random split in either paper, because no grouping holds a mutation out
of 5,000 variants of one antibody carrying 1 to 3 mutations each among 20 heavy-chain positions.

---

# SECTION B. The noise grid changes

## B1. The outlier-only condition

Her words, 2026-12-16: "okay then test it only with that condition, whats the problem?" So
`outlier_only_p05` is added as a Paper 3 regression condition in `PAPER3_KIND_ORDER`
(`tests/experiments/papers/plan.py`) so the ledger runs it, and the formula that needs it runs
there and nowhere else.

What it is. Two conditions damage a 5 per cent share of rows. `outlier_p05` moves every
training label and moves that 5 per cent much further. `outlier_only_p05` moves only that 5 per
cent and leaves every other label exactly as delivered. Measured 2026-09-23 on 2,000 Gaussian
labels at half their spread (`src/kirby/noise_spec.py`): the outlier-only form moved 208 of 2,000
labels against 2,000 of 2,000, and the damaged rows carried all of the squared error against
47.8 per cent.

Why. `n45_detector_grading.py` records `predicted_auroc_wider`, which predicts from the size of
the injected noise alone how well a detector should score, and the measured score is compared
against it. It assumes the rows outside the damaged share kept their original labels, true
under this condition and no other. n45 ran the condition by hand because it had no place in the
ledger.

## B2. The three noise experiments the outline does not name

Her words, 2026-12-16: "okay then delete them from the ledger". n15, n20 and n36 are deleted from
the experiments ledger and stay in `noise_helpers.SINGLE_DATASET_EXPERIMENTS` so they can still be
run by hand. `PAPER3_EXPERIMENTS['noise']` is `('n43', 'n44', 'n45', 'n46', 'n47')` and
`PAPER3_FULL_GRID_NOISE` reads that entry; `tests/test_papers_ledger.py` was changed to match.
Both edits were made on 2026-12-16 and are uncommitted: verify them, do not redo them.

The outline's "Repeat measurements on `herg_ic50`" bullet still has a producer without n36: n43,
n45, n46 and n47 each build that dataset's replicate groups and n45 loads its measurements. The
outline asks for nothing n15 or n20 produces, and their own finding is already a rule inside the
five — n43 states that fitting on spaces searched on the clean labels is ruled out, and all five
search on each pass's damaged labels.

## B3. The cut that stays cut

Her words, 2026-12-16, asked whether `conformal_bh` returns to be judged on new numbers: "I said
cut it, keep it cut". n45 still grades it. Remove it, and with it the six settings she cut with it.

## B4. `weighted_hybrid` stays

Her words, 2026-12-16: "yes it should be tested". It stays as one of the feature spaces n43 fits
the nine noise-aware training methods on. No code change; record the check in 07_progress.md.

## B5. Her three unreachable hybrids

Three of her five TBD2 hybrids — `hybrid_bits__similarity` and the two `hybrid_counts__<model>` —
cannot be reached from `tests/experiments/noise/`. Reaching them needs
`similarity_space.HYBRID_SPACES` and the recipe source in `n07.fold_similarity_spaces` changed
together. Build both changes together.

Open, and in the one message of section G: whether each of the three is a space where neighbours
are found, an input of a configuration, or both.

## B6. The classification grid

Her instruction, 2026-12-16: "Open item 7 will take some time, but it can be implemented as if all
the classification noise types will be there". Build for every classification noise type. Do not
wait on that item and do not ask about it. The grid as planned is 5 datasets, 6 flip conditions,
6 levels and 3 repetitions.

## B7. `hetero_seen` is cut, and the code still carries it in prose and in a branch

Her words, 2026-12-16: "so then don't run it". The "Keep hetero_seen" line in
`PAPER_3_NOISE_EXPERIMENTS.md` sits in a column headed "Her words" and is not hers — her sentence
the same day: "I didn't write anything, that was an internal note from you". It had never run on
any dataset.

Already edited, uncommitted, on 2026-12-16: `hetero_seen` is the fourth entry of
`noise_helpers.PAPER3_CUT_CONDITIONS`; `MODEL_ERROR_CONDITIONS` is `()` in n43 and in n44;
`hetero_seen` is out of `PAPER3_KIND_ORDER` in `plan.py`; `_smoke_n44.py` expects four cut
conditions and five default conditions. Verify all five edits, do not redo them.

What is left to do: n43 and n44 still carry `hetero_seen` in their docstrings and both still have a
live `if condition == 'hetero_seen':` branch with its heavy-atom-count requirement. Remove the
branch and the prose, so the file does not describe work that does not run.

## B8. `base_2` as a space where neighbours are found

`MODEL_INPUTS` in n44, n45 and n46 is `('base_1', 'hybrid', 'hybrid__general2')` after her decision
of 2026-12-01 ("let's add second hybrid to that list, for everything. Considering those were the
results"), and the cut of the second base representation stands. n43 and n47 rebuild their own
lists with `base_2` removed. `noise_helpers.CONFIGURATION_SPACES` still holds it, and so does
`similarity_space.GROUP_SPACES`. Whether the cut covers the spaces where neighbours are found is
open: build it as a named input covering both values, and put it in the one message of section G.

## B9. The conformal flag arm: cut in one file, still graded in another

Her words, 2026-12-14, on the conformal flag settings: "sure cut them all", and 2026-12-16: "I said
cut it, keep it cut". `n44.CONFORMAL_FLAG_SETTINGS` is `()`, so that arm runs at no setting at all.
n45's detector axis comes from n44's `SCORE_DETECTORS`, which still reaches `conformal_rescaled`
through `RESIDUAL_DETECTORS`, so n45 still grades it. Two files, one cut, one still running it.
Make n45 agree with the cut.

## B10. `grouped_flip` is built and is in no run list

`src/kirby/noise_spec.py` gained the whole `grouped_flip` classification condition on 2026-12-16 —
`GROUPED_CLASSIFICATION_STRATEGIES`, the injector, the calibration ceiling and the group plumbing —
and the file itself records that she has not said it runs. No condition list in `noise_helpers`,
n44 or n45 names it. Her instruction for the classification grid is to build as if every
classification noise type will be there (B6), so wire it the way the others are wired and record
in 07_progress.md that no result of hers depends on it yet. The calibration ceiling raises when a
flip rate is out of reach: "'grouped_flip' can flip at most {ceiling} ... both are the author's to
choose."

Also in that file: `GROUPED_STRATEGIES` now means the regression pair plus `grouped_flip`, and the
old two-element meaning is `GROUPED_REGRESSION_STRATEGIES`. Check every caller of
`GROUPED_STRATEGIES` gets the meaning it expects.

## B11. The cutoff sweep's portion of the grid

Decided by her, 2026-11-09: datasets `qm9`, `herg_ki`, `caco2`, `logd`, `herg`; one fold ("Let's just do 1
fold" — which fold she has not said); the hybrid only as the input of the configurations ("Let's
just look at hybrid"). Her reason: "in the intial set I'll sweep the cutoffs, but I'll still be
collecting data for the main grid, two birds, one stone."

Open, as named inputs with no default: the noise conditions, the levels, which cleaning methods
get the cutoff test, and which fold.

## B12. What is already built, and gets verified not rewritten

Verify each against the code and record the result in 07_progress.md. Do not rebuild one that is
there.

- The three cut conditions `dense_oofmse`, `hetero_hidden` and `sparse_dprime_up_p10`, in
  `noise_helpers.PAPER3_CUT_CONDITIONS`. Her words: "Yes cut the noise from all".
- Level 0 running once, through `noise_helpers.level0_owner`, under `gaussian` on a regression
  dataset and `uniform` on a classification dataset, in n43, n44 and n45; n46 keeps its own because
  its censoring family differs by condition; n47 reads level 0 inside itself.
- The standard cleanup run in n44 carrying no put-back, no shuffled detector scores and no shuffled
  cleanup results, and the variant cleanups run under `KIRBY_N44_SECOND_RUN` adding them for the
  results she names. Her words: "First the results, then the checks for what I need".
- `reliability_weight` running once per neighbour setting instead of once per detector.
- Time recording in `tests/experiments/noise/noise_timing.py`, on for everything. Her words: "yea
  just record the times of everything".
- Three repetitions, one under censoring. Her words: "Don't modify the draws thats legit".
- Five folds and the dataset's two decided models, unchanged since 2026-10-30.
- Censoring on every dataset ("nah keep censoring in for everything"). Larger datasets excluding
  QM9 run fewer levels ("LARGE DATASETS EXCLUDING QM9 RUN LESS"); QM9 keeps all of them ("that's a
  really important baseline to have").
- No repeated work: "just make sure the same thing doesn't get run multiple times".
- Every cliff number out of n47 and into the cliff experiments, under every definition. Her words,
  2026-11-09: "It should never use the old rule, it sohuld be swep aross all ways of determinign
  ACs like everything", and "every cliff number lives in one place, with every definition", "yes".

Any n43 to n47 result or checkpoint written before 2026-12-01 carries a different input list in
its fingerprint, so it does not resume.

---

# SECTION C. The queue, and the fold-0 checkpoint

## C1. Representative datasets run fold 0 first

Her words, 2026-12-16, replacing the 60-per-cent measure entirely: "I don't fucking know / Better
yet - choose some representative datasets, make sure they're prioritised higher in the queue
(again, the thesis ledger did a GREAT job of this) / make sure those are filled for fold 0 before
all else, then I'll make the cuts. The rest of the experiments can keep going, it's more of a
checkpoint of telling me to make the cuts and until they are made, prioritise other datasets
mkaing progress (especially ones low on the queue, this killed me in the thesis) while you wait
for me to manually decide ont he cuts".

Three things, no percentage counted anywhere:

- A named set of representative datasets runs fold 0 ahead of everything else. The set she has
  agreed for this checkpoint is the four of the similarity comparison — `herg_ki`, `caco2`, `qm9` and
  LogD. Her words, 2026-12-14: "sure I like this".
- When fold 0 of those four is in, the ledger tells her to make the cuts. It is a checkpoint, not a
  gate: nothing stops and nothing is held waiting for her. Her words: "you don't need a formal
  pause, just after fold 0 the queue gets shifted".
- While she decides, the queue favours the datasets that have made least progress.

The thesis ledger already does the priority part, in `default_priority` in
`tests/experiments/orchestrate/plan.py`: a dataset on its small-first list gets 10 plus its place
on that list, one on its large-last list gets 300 plus its place, everything else 100 plus its
row count over 100, lower running first. The experiments ledger has no equivalent;
`ledger.py set-priority` sets one by hand. Port the mechanism, not the thesis ledger's own dataset
lists. Do not name or open the datasets the last section of CLAUDE.md excludes.

Fold 0 of n43 to n47 runs first through `KIRBY_NOISE_ONLY_FOLDS=0`, with folds 1 to 4 as the
separate step `paper3_noise_rest` written to `<run>/noise_rest/`, which starts only when nothing
else anywhere can. Verify that, and that `KIRBY_NOISE_ONLY_FOLDS` picks folds of the same split.

## C2. What the review at that checkpoint reads, and what it produces

- Only new results. Her words, 2026-12-16: "yea so it should only look at new results at this
  point, it's really concerning this is even coming up". So fold 0 of today's code from the current
  run, and nothing else. The old results are not read, not even where the code has not changed.
  Anything a previous chat concluded from them is not evidence here.
- Recommendations, never cuts. Her words: "i mean... it can be cut but it should be flagged. I'm
  making the final cut decisions not a script. the script is making recommendations". An entry that
  once rose above the untreated score is not protected from being cut, but every recommendation to
  cut one carries that fact beside it.
- The refit spread is a comparison point, not a cutoff. Her words: "it's not a hard rule, its a
  point of discussion if there's on nonsignificant gains / that is a good comparison point / but
  again, stop trying to mathify everything". No gain is accepted or rejected by it and no
  significance test is run. Compare against the dataset's own spread, not one number for
  everything; the 2.66 per cent for the DNN and 1.61 per cent for LightGBM are medians across
  datasets and hide the small-dataset case she names.
- The more-data list is not carried into the checkpoint. Her words: "this is not a valid question /
  after the cutoff point where I make decisions, it should have suffiicent data".
- Her pooling rules hold in anything that reads these results. Never pooled: each kind of noise, the
  two outlier conditions as two, each dataset, each noise level, each old experiment, each setting
  of a method, each detector and cleanup pairing, each neighbour setting. Pooled: the repetitions of
  the noise, in the same experimental setup. Every result is stored per model and per model input,
  so a question about one model or one input is answered from the stored table at once.

---

# SECTION D. The cliff work

## D1. The cliff settings file, as she closed it

- `representations`: her TBD2 set, with the first and second base representations as the code's
  `base_1` and `base_2`, which `top_base_reps` computes per fold and per model. Her words,
  2026-12-15: "top two bases". TBD2 itself she closed 2026-12-03, "Final set, no more discussion":
  the two base representations, ecfp4, the similarity search on binary features only, the general
  search on binary and count features for each of her two models, the kNN search, and the general
  search over the whole pool for model 1.
- `definition_scope` stays `["per_fold"]`; `whole_dataset` does not run. Her words, 2026-12-15:
  "training only - wouldn't anything else be considered data leakage?"
- `held_out_cliff_rule` stays `["same_as_training"]`: a held-out row is a cliff row when
  it is similar to a training row and their activities differ by more than the gap. Her words,
  2026-12-15: "go with rule one".
- `hybrid_overlap_cutoffs` and `pair_shares` both stay `"all"`, so a run gives 14 fixed cutoffs and
  7 shares of pairs per hybrid and the code picks none. Her decision of 2026-12-01; no later session
  narrows either list. Her reason: "The whole point of the hybrids is its flexible ... I don't think
  its appropriate to decide now."
- `train_cliff_model_on_moleculeace` stays `true`, her decision of 2026-11-27.
- `target_cliff_shares` stays at the three she chose on 2026-12-04: 25, 35 and 45 per cent. Her
  words: "A range of a few. Three values." then "okay thats good, set that". The nine candidates
  stay listed as candidates and only those three run.
- `coefficients` holds her five: manhattan, cosine, minkowski p=0.5, tanimoto, dice. That list is
  open (D8) and the code picks none of it.
- `outlier_shares`, `hybrid_feature_kinds` and the two model-input settings carry no quote of hers
  in the settings file. The two model-input settings hold base_1, hybrid and hybrid__general2,
  which is her 2026-12-01 sentence read as covering them; `outlier_shares` and
  `hybrid_feature_kinds` are at "all", which runs every candidate.
- `representations` is still `"all"`. Her decision of 2026-12-15 is "top two bases", so this is the
  one setting in that file that has not been changed to match her sentence. Change it to her TBD2
  set, with the first and second base representations as `base_1` and `base_2` through
  `top_base_reps`, per fold and per model.
- `pair_training_scope` is read and then never used: nothing downstream branches on it, so the
  pooled half of her classifier sweep has never run and cannot be told apart in any stored row.
  Wire it.

## D2. The support vector machine on the `moleculeace_*` flags

Her words, 2026-12-15: "add it untuned". So `MODELS` in `moleculeace_cliff_model.py` gains svm at
its factory's default settings, and the random forest and LightGBM stay untuned as they are.
Nothing in Papers 2 or 3 tunes a model. Her words of 2026-11-28 also stand: "obviously I'll want to
try this with hybrids in the full set of experiments, my hope would be it works better with
hybrids", so the hybrids are inputs there too. Store the per-dataset best, not only the median over
datasets: "I've never cared about averages. I would only in practice use the BEST one ... This is a
TOOL."

## D3. The 30 datasets, and the hybrid that never built on any of them

Her decision, 2026-12-03: "include it, all 30".

⛔ **No hybrid definition has ever run on a `moleculeace_*` dataset, and the decision about the share a
moved gap aims at was read off a run with no hybrid in it.** `decided_grid.json` holds 62 datasets
and no `moleculeace_*` row, so asking for that dataset's per-fold searches raises "has no row in
DECISIONS.md (Step 1). Its two models and its cuts are undecided, so no search is run for it." The
raise is caught and recorded, so the run finishes and every dataset's stored result carries the
hybrids refused for both input kinds. That is verbatim in the stored all-30 result and in the
one-dataset timing run.

So the claim in `AC_GRID_TEST_PLAN.md` that `moleculeace_agreement.py` builds its own hybrid per
dataset at run time is wrong: it tries to, and the attempt is refused on all 30. Build the route that
lets a hybrid build on their rows, and say in 07_progress.md that the 2026-12-04 reading behind
25, 35 and 45 per cent held no hybrid.

A per-fold run on their datasets needs the representations and the scaffold groups, and raises
"run `build_moleculeace.py`" without them. The 15 missing representation files are about 25 minutes.

## D4. A label difference of exactly 2.000

Her word, 2026-12-15: "sure", to 456. The strict comparison in `cliff_rules._far` stands, and
`src/kirby/datasets/chembl_qsar.py` changes its `delta >= ac_threshold` to a strict `>` so its
printed count agrees.

## D5. mmpdb, and which published work Paper 3 compares against

Her words, 2026-12-15, on installing mmpdb: "shouldn't install it? I fail to see how this is a
blocking issue". So mmpdb is installed and the matched pair lists are built for her
small-row datasets, which makes `matched_molecular_pairs` a cliff definition on every one of
them rather than only the three `chembl_qsar_*` datasets whose loader ships pairs.

The published comparison points become Dablander et al. 2023 and Cuccarese 2026, both of which
classify pairs. GraphCliff, SemiMol, CheMeleon, MaskMol, MTPNet and ACtriplet are dropped as
comparison points, checked on the web 2026-12-15: every one predicts label and is graded against
the `moleculeace_*` stored flag, so none produces a cliff flag to compare against. So
`definition_agreement.py`'s reading of `/Volumes/seagate/external_cliff_flags/` is not something
to chase; leave the code able to read a flag file and expect none.

## D6. The producer crashes on its own argument

`tests/experiments/cliffs/cliff_sets.py` is the producer; the other scripts in that folder read its
stored per-row flags. Its `main` passes an empty config, so `--folds 0` alone raises
`KeyError: 'n_splits'`. Found 2026-12-16 by running it. Fix it so the fold count comes from her
five-fold split and `--folds 0` means fold 0 of that split.

## D7. M and L are named inputs with no default

`cliff_aware_cleanup.py` fits on the labels as delivered (D), on what the label-handling method
returned (D'), on that with the cliff rows put back so it touched none of them (D''), plus a
control sparing the same number of non-cliff rows. No noise is injected in it, and it has not
run. It was written from her own paragraph, and it is the reading she named for judging a cliff
definition: "I recall defining a cliff in MANY ways / and one of the ways I would like to assess it
is if you train with and without cliffs during noise removal".

Her words for what M and L are: "Look at the best outlier detection methods, call one M, and then
subsequent best label handling methods, call one L". The three pairs in `CLIFF_SETTINGS.json` are
for testing only — her words: "yes I like these but they are ONLY to be used for testing". Build M
and L as named inputs with no default, so naming them at the checkpoint is all she has to do.

Her two versions of that test, 2026-12-01: "Yes try both - but just try it across different levels
of noise, one being no noise added". So the five setups run at every noise level the dataset gets,
level 0 among them. Where M flagged no cliff row, D'' equals D' by construction; the code
records that rather than reporting a null difference.

## D8. The coefficient lists

Her words, 2026-12-16: "okay so this needs to be the same as list 2", after "shouldn't this be the
same as list 2" and "Yes - it's the same question. Which formula measures how similar two rows
are." So `tests/experiments/cliffs/hybrid_metric_scores.py` stops taking its coefficients from
`simeval.py`'s per-feature-kind lists and reads the cliff coefficient setting instead. Two
consequences: the comparison re-runs once that setting is decided, so every number it produced is
provisional, including those written into `PAPER_3_OUTLINE.md`; and her five hybrids were chosen
from those numbers, so the choice of hybrids may change when it re-runs.

Which coefficients are in that list is open. Her words the same day: "stop writing stuff, nothing
has been decided except list 1". So the list is a named input and the code picks none of it.

Leave finding a row's nearest neighbours alone. Her verdict, 2026-12-16: "SETTLED" — manhattan,
cosine and minkowski p=0.5, and only manhattan and cosine above 5,000 rows, decided 2026-10-05
and recorded in `tests/experiments/framework/KNN_SEARCH_SPACE_RECORD.md`. `similarity_space._CDIST`
refuses every other name on a feature space, and that stays. Tanimoto enters only through the fixed
ECFP4 bit space `tanimoto_ecfp4`, never on a hybrid.

Two things went wrong when that list was carried into the cliff settings, her words "that was a
mistake": the dataset-size rule is gone, so all five coefficients run on every dataset; and Tanimoto
and Dice apply to any 0/1 or count representation rather than only the fixed ECFP4 bits. Build the
cliff coefficient setting so both are expressible, and record which the code does today.

Her decision of 2026-12-15 on the similarity experiments' list: "euclidean should stay in list 3".
So `distance_config.DISTANCE_METRICS` keeps manhattan, euclidean, cosine, minkowski p=0.5,
tanimoto_minmax and dice_minmax.

## D9. The binary search, and the duplicate on QM9 and LogD

Her words, 2026-12-16: "So there should be an automatic check to see if by chance, the search
already has a binary result, or a binary search was done?" So before the count-allowed hybrid
search runs, the two sets of representations are compared, and when they are the same the binary
search's result is reused instead of searching again. Her name for the search over the 0/1
representations only: "binary search. call it that".

What it is. `RESTRICTIONS` in `tests/experiments/cliffs/binary_hybrid.py` is `('bits',
'bits+counts')`, and `restricted_pool` keeps the binary representations for the first and the binary
plus the count ones for the second. `representation_kinds` decides each representation's kind from
its values, never its name. On QM9 and LogD no representation in the pool has count values, so both
restrictions keep the same list and the two searches return the same hybrid, stored under
`hybrid_bits` and `hybrid_counts`. Nothing notices today.

## D10. The row goal 2 needs

Her second goal, her words: "ideally, proof that using hybrid features hand-picked for the
dataset/model or even the similarity task (similarity hybrids) outperforms standard base feature
sets". `candidate_hybrids` in `hybrid_metric_scores.py` builds hybrids only, so no single
representation is scored and the table cannot say a hybrid beats a base feature set. Her TBD2 line
names which belong in it: the top base representation plus ecfp4, or the next best if the top is
ecfp4. Build those rows beside the hybrid rows.

## D11. S04's question, whose script has never run

`tests/experiments/cliffs/error_by_cliff_status.py` computes held-out prediction error on cliff
rows against non-cliff rows under the new definitions. Her outline asks for it: "S04 - do
models predict better/worse for ACs compared to non-ACs?". Smoke it and fix what it hits.

## D12. What is already built, and gets verified not rewritten

- `cliff_rules.cliff_sets` returning `n_cliff_molecules` and `pct_cliff_molecules` per definition
  per fold, which is the count her outline asks for.
- The two rules fixed on 2026-10-06: two measurements of the same row are never a cliff pair,
  and the cliff set is built per outer fold from that fold's training rows only, with a
  held-out row counting as a cliff when at least two similar training rows differ by more
  than the gap, so no held-out label is read.
- The breadth problem, measured 2026-12-16: a framework run over 13 candidate coefficients on `herg_ki`
  fold 0 produced 7,980 cliff definitions (cosine 1,344; tanimoto 1,344; dice 840; tversky 504;
  eight plain distances 448 each; soergel 336). The cleanup stage fits a model per definition times
  detection method times label-handling method times downstream model times feature space, which
  does not run at that breadth. Record the count your settings produce before any run that fits a
  model per definition, and say what it is.

---

# SECTION E. The outline's nine experiments

Her words, 2026-12-16: "I reorded the experiments after the thesis, the list written is the outline
is what SHOULD be implemented for paper 3 / If it's not, that needs to be changed." So all nine run:
`opig_activity_cliff_qsar`, `s01`, `s02`, `s05`, `s08`, `s09`, `s10`,
`opig_moleculeace_cliff_check`, and the hybrid comparison across the metrics.

Her standing rule from the same day: "many experiments were cut - if they're not mentioned in the
outline DO NOT run them."

## E1. The four with no ledger entry

`PAPER3_EXPERIMENTS` gives entries to five: s01, s02, s05, s08, s10. The other four have none, for
two reasons. `opig_activity_cliff_qsar`, `opig_moleculeace_cliff_check` and
`hybrid_metric_scores.py` each read several datasets to make one comparison, and the ledger's entry
is one dataset. `s09` does run on one dataset and simply has never run.

Her closure, 2026-12-16: "the structure of the ledger sohuld be roughly copied - just running the
proper set of expeirments, defined in the outline", and "SO WRITE IT DOWN AND MAKE SURE ITS
IMPLEMENTED CORRECTLY BY THE IMPLEMENTATION CHAT". The thesis ledger
(`tests/experiments/orchestrate/plan.py`) already runs experiments that read several datasets,
through `build_cross_rows` and `opig_table`; the experiments ledger has neither. Copy that part
across and run her outline's list. The write-up is `HANDOFF_PAPER3_LEDGER_2026-12-15.md`.

## E2. s01

Report the correlation between the distance separating two held-out rows and the absolute
difference in their labels, per dataset, per representation, per distance, with its spread across
folds. Leave out the two other things the file scores — how often a row's nearest training
rows have a far-away label, and the SALI value of each pair. The
outline: "Leave both out." Do not report which representation came out best; they are scored at the
number of features each one has, 40 to 17,920.

## E3. s02

Two changes, her words of 2026-11-02 as the outline records them. Choose the single representation
the hybrid is compared against by this same correlation, measured on the fold's training rows;
the thesis run chose it by how well a nearest-neighbour model predicts in it. The correlation for
every single representation is already in s01, so this changes which representation is named, not
what is computed. And compare importance-weighted features only with importance-weighted features,
plain with plain.

## E4. s05

Report both readings: the setting fixed in advance (Manhattan, 5 neighbours, 1/rank, features as
they are), and each fold given the setting that scored best on the other folds' held-out rows.
One change is open, her words of 2026-11-02: either give the two sides the same number of options,
or choose each fold's setting on that fold's training rows. Build both as a named input with no
default. Until one is chosen the second reading carries the option counts beside it, so the code
stores them. The hybrid side has 6 feature spaces against 2 single representations, each scored over
18 settings, 12 where the dataset has two distances.

## E5. s08

Sweep both sides over the same budgets. In the thesis run prediction was swept over the general
search's budgets and distance over the kNN search's, so on three datasets the two could only agree
at 500 features. Report ties as ties: `_best_budget` breaks a tie silently toward the smaller
budget today, and the per-budget means are stored but a tie is never labelled.

Two of her decisions disagree here and the outline wins. The file's own docstring records "DECIDED
2026-10-06 (Adelaide delegated): budgets unchanged", and `--budgets` on the command line is
accepted and ignored with a printed line. Her outline, written later, asks for both sides swept
over the same budgets, and her rule is "HOW MANY TIMES MUST I SAY THE OUTLINE IS THE SOURCE OF
TRUTH IN MOST CASES". Implement the outline and record the superseded line in 07_progress.md. Do
not ask her about it.

What the code does instead today, which is worth keeping beside the new sweep: `results`
`budget_grids` carries the general budgets, the distance budgets and their intersection, and
`optima_differ` is left unset unless each side scored at least three distinct budgets.

## E5b. The bug that costs every experiment its similarity hybrid

`fold_similarity_selection` passes `require_full` twice, through `top_hybrids_across_models` into
`top_hybrids`, and raises `TypeError`. So the shared selection returns no similarity hybrid on
every fold. s02 works around it in its own file by re-reading the top similarity hybrid from the
same memoised search. s05, s08 and s10 carry no such workaround, so on all three the
`similarity_hybrid` arm lands in the missing list on every fold with that `TypeError` as its
reason.

Fix the shared helper, and remove s02's workaround once it is fixed. Her similarity hybrid is one
of the candidates her TBD2 list names, so three of the outline's experiments are reporting without
it today.

## E6. s09

It has no current result. Its folder holds one file, written 2026-09-05 and renamed on
2026-09-11 to say it asserts Manhattan inputs and is unstamped, so the outline's "no folder exists"
is out of date by that much. It fits nothing and assembles the per-fold
hybrid-minus-representation tables from s02, s04, s05, s06 and s08. Two changes the outline names:
s04 and s06 are not in this paper, so those inputs become optional rather than required; and it
pairs each hybrid with the single representation its input chose, so s02's change of that choice has
to land before s09 reads it. Run it last.

On the first of those: nothing in s09 hard-requires s04 or s06 — an absent input is skipped and the
refusal only fires when no dataset produced any metric field at all. What still treats them as
expected is the docstring's dependency line, the four s04 and s06 metric fields in `METRIC_FIELDS`
and `HELDOUT_METRIC_FIELDS` which make the missing-metric report name them per dataset, and the
printed `Missing s04_activity_cliffs` line. Change those four places, not the control flow.

On the second: `_read_s02` reads the pairing out of s02's stored file, so s09 reproduces whatever
s02 chose and re-pairs nothing. Landing the s02 change is the whole fix.

## E7. s10

Do not report the Gaussian process. Report the support vector regressor as the kernel case and say
the Gaussian process did not converge under weighting, with the count of fits that ended at a
length-scale bound, taken from a dataset that is in this paper. The exponent applied to the weights
and whether they are rescaled are open in the code: named inputs, and record whatever a run uses.
Both are already stamped into the result, through `KIRBY_IMPORTANCE_EXPONENT` (0.5 when unset) and
`KIRBY_S10_WEIGHT_CONVENTION` ('mean1' default), so what is missing is only that the outline says
they must be written down.

The outline's line "q-RASAR needs a citation; `refs.bib` has none" is out of date: `refs.bib` now
carries a q-RASAR entry. Leave her outline alone and record this in 07_progress.md.

What the code does today instead of dropping the Gaussian process: every fit still runs and is
stored, and each cell carries `both_fitted_per_fold`,
`n_folds_either_arm_at_bound_or_constant`, a delta over all folds and a delta over the folds where
neither arm ended at a length-scale bound and neither predicted one number. So the count the
outline asks for is already computable; what is absent is anything marking the Gaussian process as
not-for-the-paper.

## E8. The hybrid comparison across the metrics

Four metrics evaluate a similarity space and may rank the candidates: the nearest-neighbour
prediction, MODI, the share of violating pairs and BEDROC. Three are diagnostics and never rank
anything: agreement with ECFP4 Tanimoto, cliff AUROC, and the downstream noise column. Her reason,
2026-12-03: "I'm challenging the premise that ECFP4/tanimoto should be the standard similarity
metric, so a comparison like this is a real-world extension/test of ECFP4/Tanimoto agreement".
Patterson stays in the code and out of the table.

The downstream column is rebuilt before the paper reports it: one column, the share of the lost
score a cleanup wins back on each of the three training sets of the put-back test — the damaged set,
the set cleaned without cliff-awareness, and the set cleaned with it. Its detector and its cleanup
are M and L, not the fixed pair inside `simeval.py`. Her words: "I just need a good all-around
detection method that will help me show using the hybrid reps help". What is in place now is one
fixed pair: each row's label against the median label of its 5 nearest neighbours, corrected by
a distance-weighted estimate from the same 5 with every row moved.

Her settings of 2026-11-18, unchanged: that fold's training rows only ("Over that 80"); the
2,000-feature budget cut ("Let's cut the 2K runs for this set of experiments"), so 10, 25, 50, 100,
250, 500 and 1000 features; four datasets `herg_ki`, `caco2`, `qm9` and `logd` ("we're obviously not running
`herg` or `herg_blocking`"); the two noise metrics at the outliers and gaussian conditions at level 1;
no dependency on the Seagate drive ("This will be done in interactive sessions on the server - I'll
need a complete set of commands to run it. No dependencies on seagate"). How many repetitions and
how many folds are open: named inputs, no default.

Twelve candidates, not eight: her TBD2 list has eight entries, three of which are not hybrids (the
two base representations and ECFP4), and a search given a restricted input splits four ways. The
script's own header says the number is not fixed at eight.

### What the code does not do yet, for this entry

- The eight-grounded split does not exist. `simeval.EVAL_IS_ACTIVITY_GROUNDED` marks eight of its
  nine metrics label-grounded and one not — cliff AUROC, because its dataset reads ECFP4
  Tanimoto. Her decision of 2026-12-03 is a four-ranking, three-diagnostic split, which moves the
  two noise metrics and the agreement with ECFP4 Tanimoto into the diagnostic half as well. The
  code has to carry her split, not its own.
- A dataset with no ECFP4 representation kills the run. `tanimoto_similarity_reference` raises when
  none of `ecfp4`, `ecfp` or `morgan` is in the dataset's representations, and that call sits
  outside the try that turns a failure into a recorded refusal. Her four datasets all carry ecfp4,
  so the 2026-12-03 run was safe; `adme_hlm` and the antibody sets would stop on fold 0.
- A dataset with no scaffold groups kills the run the same way, because the nearest-neighbour
  metric splits on them.
- A dataset with no 0/1 representation silently loses six of the twelve candidates. The restricted
  search raises that the binary list keeps none of the dataset's representations, that one is
  caught, and the run continues with six rows where the paper's table wants twelve. Record the
  count per dataset.
- The grouped conditions are given the wrong grouping. The injection passes the fold and scaffold
  grouping, while `kirby.noise_spec` says `grouped_wider` and `grouped_shifted` need the grouping
  built from the rows' own structures, "NOT the fold-geometry grouping, which merges every
  acyclic row into one group and would let a single draw move all of them at once". The check
  is only for a missing grouping, so this produces numbers rather than raising. Her default
  conditions for this comparison are outliers and gaussian, so no number of hers is affected yet.
- Only one noise level runs per invocation, because the level is a scalar on the command line.
- Under gaussian every training label is damaged, so the detection AUROC has no negative class and
  is undefined. The row already records that; keep it.

## E9. The metrics against each other

An analysis to do once the results are back, not a setting and not something the run answers. Her
words, 2026-11-06: "It would be really interesting to compare, see what's produces the same rankings
vs what's unique vs what tracks with other results (what's useful)" and "indicate that this is
something we have to analyse once the results are back". Build nothing for it now beyond storing
what it would read.

## E10. Two counts in the outline she has already settled

- Nine methods for learning with noisy labels, not twelve. Her word, 2026-12-16: "yes". The outline
  now reads nine, which is `LNL_METHODS` in `n43_noise_aware_training.py`. The three cuts stay named
  below it. No code change.
- Five methods under clipping, which n46 runs alongside six more. Closed 2026-12-16, no change and
  no cut. The five are list 2 of section `#s6` of her audit page: constant lift, truncated-normal
  mean, censored EM, own lift, and delete clipped. Winsorising is in list 1, not one of the five,
  and n46 runs it under clipping as well. The XGBoost accelerated-failure-time interval model she
  took off list 2.

## E11. One dataset the outline asks for and the code cannot build a hybrid for

`DATASET_REPS` in `tests/experiments/complexity/complexity_helpers.py` has entries for 59 datasets
and no entry for `herg_ic50`. The outline asks for "Repeat measurements on `herg_ic50`". Check
whether n43, n45, n46 and n47 run on it as the code stands. If a representation list is needed,
that list is hers: the one message of section G.

---

# SECTION F. The cliff work the ledger plans and the outline does not name

`plan.py` plans four pieces of cliff work on every dataset — `cliff_sets`,
`definition_agreement`, `error_by_cliff_status` and `cliff_aware_cleanup` — and not one of those
four names appears in `PAPER_3_OUTLINE.md`, which refers instead to "the two cliff experiments".
Four planned against two named, and which two is not stated.

Her rule says an experiment the outline does not name does not run; her closure of item 27 says to
run her outline's list and copy the ledger's structure. Both of her sentences point at the outline,
and the outline names two without saying which. This is the one thing in this brief that cannot be
settled from her documents: it goes in the one message of section G, with what each of the four
computes in one line, so she can name the two.

Build all four so they run, and leave which of them the ledger plans as her answer.

---

# SECTION G. Smoke tests, the server run, and the one message

## G1. Local smoke tests

Every item above is smoke-tested with normal settings, time-boxed, locally, before the server run. A
smoke test is never reported as a result. Her rule: "Dumb things like versions you can figure out on
your own. Same with smoke tests. Don't tell me something needs to be debugged, just do it". A run
that fails is a bug: fix it and re-run without asking.

Check that nothing else changed: the pieces of work you did not touch give identical results before
and after. List every difference and its cause.

## G2. Server smoke tests

Her words, 2026-12-16: "i'll need additional smoke testing on the server at the end before I
formally queue up all the paper 3 experiments in the experiments ledger".

A separate ledger run root, every changed piece of work, outer fold 0 only, normal settings,
time-boxed, through the same worker and ledger path the real runs use. Give her the submit lines,
each verified against partitions, queues and limits first, with no placeholder in any command. She
runs them.

After the smoke run, read every result before anything else is started. Report one table: one line
per piece of work, with status, seconds, and the score pair in the dataset's own metric. Fix every
failure and give her the re-run line.

## G3. The one message

These are the questions this brief leaves her. They go in one message, after everything that does
not depend on them is built. Each one gets its candidate values with their units and one
recommendation:

- The search count inside the noise experiments (A1): pruned at roughly 280 hours per dataset
  against fast's 29.
- Whether each of her three newly reachable hybrids is a space where neighbours are found, an input
  of a configuration, or both (B5).
- `base_2` as a space where neighbours are found (B8).
- Whether `herg_ic50` needs a representation list (E11).
- Which two of the four cliff pieces of work the outline's "two cliff experiments" are (F).

One thing in that message is not a question but a correction she has to see, because a decision of
hers rests on it: no hybrid has ever built on a `moleculeace_*` dataset, so the all-30 reading her three
dataset shares were chosen from held no hybrid at all (D3).

Nothing else. Then she runs `ledger.py extend --all` and keeps all three search steps open in
`RUN_SETTINGS.json`. Never `replan`.

---

# Her standing rules

- Never cut a dataset, model, method, condition, level or budget to save compute. A cut needs a
  stated reason: degenerate, broken, or undefined.
- Do not add methods, models, datasets or experiments she did not name. Every new one adds to the
  grid she is cutting. Her words: "I AM NOT RUNNING THESE FOR THAE SAKE OF RUNNING THEM".
- A finished result is read and reported before anything else is started.
- "Worked" means raised the top score, her definition in `PAPER_3_OUTLINE.md`: the best treated
  held-out score beats the best untreated score, across all models and all representations, on the
  same damaged training labels. The two support checks — shuffled detector scores, and QM9 — are
  tests, not the result, and never sort or rank a method.
- QM9's three properties are the only clean data. A cleanup that raises a measured dataset's score
  with no noise added has found real noise: a success. The ideal method does that and leaves QM9
  unchanged or slightly worse.
- Score pairs in the dataset's own metric, never tallies of how many won. No significance tests.
- Nothing is tuned. No model in Papers 2 or 3 gets hyperparameter tuning.
- Use only words from `VOCABULARY.md`. Never "read-across", "SAC", "arm", "pool", "cell", "round",
  "stage", "knob", "recipe", "scorer", "piece", "dose", "columns", "the unit", "unit", "wrongness".
  Say noise-aware training for n43. Say representation, not view, in Paper 3. Say features, not
  columns. Say folds, not rows. Say "binary search" for the search over the 0/1 representations.
- Never quote line numbers to her.
- Never write a verdict of yours into her documents. If something is unverified, say so in the same
  sentence as the claim.
- Temporary files, logs and models go under /Volumes/seagate, never /tmp or the boot disk.
- One heavy local job at a time.
- Never ssh or scp. She runs every server command. Verify every submit line against partitions,
  queues and limits first. No `rm` in anything she pastes, because she re-pastes them.
- Never open vim, an editor or a pager.
- No patient data anywhere: TCGA, ANNITIA and NHANES never appear in the paper, the outline, any
  figure, table, count or handoff, and their files, loaders and caches are never opened. Leave them
  out of every dataset count. Do not touch Connectome.
- Commit when she says commit: `git add -A`, then commit, untracked files included.

# Her complaints, so they are not repeated

- "STOP GIVING ME CONFUSING PARAGRAPHS ONE FUCKING SENTENCE". One fact per sentence, one question
  per block.
- "NEVER quote line numbers to me like I have the code memorised".
- "you're losing me" — every sentence names its own subject. No pronoun carrying a noun across from
  the sentence before.
- "what are these fractions?" — never a bare fraction, ratio or count. Say what the top counts and
  what the bottom counts before the number.
- "I don't understand your suggestions" — say what a thing is, and whether it is already in her
  pipeline, before proposing anything about it.
- "This chat was supposed to get me the data I need to make those decisions and MOVE ON."
- "I KNOW HOW YOU LOVE SHORTCUTS NOT FUCKING TODAY".
```
