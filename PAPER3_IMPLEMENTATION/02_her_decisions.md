# Her decisions, with her quote and the date

Every decision on the 30 open items, copied from `OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md`
and `OPEN_ITEMS_5_TO_14_DECISIONS.md` without rewriting. Nothing here without her words.

A later dated line wins over an earlier one. Where this file and an outline disagree, the outline
wins: her words, 2026-12-16, "many experiments were cut - if they're not mentioned in the outline DO
NOT run them", and "The outline is closer to the source of truth than the code."

The items are numbered as her list numbers them, not in the order they were closed.

---

## Decisions as she makes them

(Her sentence, dated, under the item number. Nothing written here without her words.)

**1, which search settings each kind of search runs.** 2026-12-16: "yea I need pruned". So
`experiments_search` becomes `pruned`, and the searches that run inside the noise experiments
run the complete space with the calibrated pruning schedule as well, in place of today's
fallback to the per-dataset record in `decided_grid.json` with pruning off. Measured on fold 0
of the papers run, 15 datasets: pruned returns full's own winning configuration in 222 of 240
dataset, model and budget cells, costs 52 to 98 per cent of full's compute, and keeps the whole
gain over the best single representation in 26 of 30 dataset and model pairs. Fast costs 4 to
14 per cent, carries only one importance method of three, and on three pairs its best hybrid
scores below one representation used alone. What this still waits on: her count for the
searches inside the noise experiments, since at 16 searches per arm per fold pruned is roughly
280 hours per dataset against fast's 29.

**2, how jobs reach the queue.** 2026-12-16: "rely mainly on sbatch, but if I want to manually
speed things up i'll use srun", and "there is no rule this or the other. In previous chats I may
have said 'this is not for srun' but I meant that specific task." So `queue_ledgers.py submit`
is the normal route and srun sessions are hers to add on top. Both run the same
`ledgers_worker.sh` and record into the same `ledger.json`, so neither changes what runs. What
she wants it to achieve, her words: "Failproof way to get all my results in, with as many
sbatches and sruns as I can manage", with jobs queued continuously -- "once the expeirmental
ledger is ready to go, I'm just going to continuosuly add jobs to it, I want to be able to have
lots of jobs queued up so it'll just keep going through it" -- and "If something fails, then the
ledger moves the worker onto the next thing".

Still open under it: the wall. `queue_ledgers.py` asks only three shapes per cluster today,
`medium,long` at 47:59:00 and 23:59:00 and `short` at 11:59:00, and takes the full wall unless a
shorter one starts more than 6 hours sooner (`PREFER_LONG_H`). Her words: "48 hours is not
necessary either, you need to do more research into long partition and queue times. Don't limit
yourself here. Be aware the longer the time request, the longer the queue, but that level of
compute might come in handy." The Oxford ARC user guide gives the long partition a default limit
of one day and says a longer `--time` must be set explicitly, but publishes no maximum for
`short`, `medium` or `long`, so the ceiling has to be read off the clusters themselves.

**3, the Paper 3 crash check.** 2026-12-16: "its a good thing to build and have me run
manually, but it doesn't need to be formally queued." So `see_every_kind.py` gains a `paper3`
word alongside `screen`, `searches` and `paper2`, she runs it by hand in a session before Paper 3
units are queued, and it becomes no step in the ledger. Why it is worth building: Paper 3's
categories are similarity, noise and cliffs, and `cmd_paper2` runs only complexity and
similarity, so noise and cliffs have never been started by the tool. On herg_ki those two are 39
of the dataset's 44 planned Paper 3 units, and a unit whose job dies gets 4 attempts
(`MAX_ATTEMPTS_STALE`) before the ledger treats it as stale.

**4, the two Adams scans.** 2026-12-15, found in the transcript on 2026-12-16: "why would you
limit it to small molecule only? And can you see the list of the datasets? The outline is closer
to the source of truth than the code - and I'm worried this isn't the only discrepency." So
`flab_expression_adams` and `flab_binding_adams` move out of `PAPER2_ONLY` into
`PAPER3_DATASETS` in `tests/experiments/papers/plan.py`, and Paper 3 runs on 30 datasets, not 28.
`paper_units(3, ds)` already returns a full unit list for both -- 44 units for the expression
scan and 44 for the binding scan -- so only the dataset tuple has to change. Her outline's
dataset paragraph names them "added 2026-11-03" and records that they use random folds, the only
random split in either paper, because no grouping holds a mutation out of 5,000 variants of one
antibody carrying 1 to 3 mutations each among 20 heavy-chain positions.

The same sentence of hers is the reason items 27 to 30 exist: where her outline and the code
disagree, the outline is the source of truth.

**27, the four experiments of the run list with no ledger unit.** 2026-12-16: "I reorded the
experiments after the thesis, the list written is the outline is what SHOULD be implemented for
paper 3 / If it's not, that needs to be changed." So all nine experiments her
`PAPER_3_OUTLINE.md` "Experiments to run" section names have to run: `opig_activity_cliff_qsar`,
`s01`, `s02`, `s05`, `s08`, `s09`, `s10`, `opig_moleculeace_cliff_check`, and the hybrid
comparison across the ten metrics.

Where they stand. `PAPER3_EXPERIMENTS` in `tests/experiments/papers/plan.py` gives ledger units
to five of them: `s01`, `s02`, `s05`, `s08`, `s10`. The other four have none.

Why each of the four has none, which is not one reason but two:

- `opig_activity_cliff_qsar`, `opig_moleculeace_cliff_check` and
  `tests/experiments/cliffs/hybrid_metric_scores.py` each read several datasets to make one
  comparison, so there is no per-dataset unit for a job to claim. The ledger's unit is one
  dataset. `plan.py` records this in a comment: "c03 and the OPIG scripts read several datasets
  and are not planned yet." Her outline records the ten-metric comparison as already run by hand
  on 2026-12-03, on hERG Ki, Caco-2, QM9 and LogD, with the two metrics measured under injected
  noise to be run again once the mitigation method they read is settled.
- `s09` does run on one dataset, so it could be a unit. Her outline says it has never run and no
  folder exists. It fits no model: it subtracts each single representation's score from the
  hybrid's, per fold, using results from `s02`, `s04`, `s05`, `s06` and `s08`. Her outline names
  the two changes it needs -- `s04` and `s06` are not in this paper so those inputs become
  optional rather than required, and `s02`'s change of which single representation it reports has
  to land before `s09` reads it.

Her standing rule, added 2026-12-16: "many experiments were cut - if they're not mentioned in the
outline DO NOT run them." Checked against what the ledger plans for Paper 3 the same day. The
noise experiments are all named in `PAPER_3_OUTLINE.md`: `n43`, `n44`, `n45`, `n46`, `n47`, `n15`,
`n20` and `n36`. The five similarity experiments with units are all in her run list. The activity
cliff units are not: `plan.py` plans four on every molecular dataset -- `cliff_sets`,
`definition_agreement`, `error_by_cliff_status` and `cliff_aware_cleanup` -- and not one of those
four names appears anywhere in the outline, which refers instead to "the two cliff experiments".
Four planned against two named, and which two is not stated.

Closed 2026-12-16. Her words: "the structure of the ledger sohuld be roughly copied - just
running the proper set of expeirments, defined in the outline", and "SO WRITE IT DOWN AND MAKE
SURE ITS IMPLEMENTED CORRECTLY BY THE IMPLEMENTATION CHAT". The thesis ledger
(`tests/experiments/orchestrate/plan.py`) already runs experiments that read several datasets,
through `build_cross_rows` and `opig_table`; the experiments ledger
(`tests/experiments/papers/plan.py`) has neither. The work is to copy that part across and run her
outline's list. Written up for the implementing chat in `HANDOFF_PAPER3_LEDGER_2026-12-15.md`.

**28, twelve methods or nine.** 2026-12-16: "yes", to changing the outline's number to nine.
`PAPER_3_OUTLINE.md` said "the twelve methods for learning with noisy labels" while the notes
directly below that line record three cuts of hers -- two variants using the network's
uncertainty, dropped 2026-10-30, and Jo-SRC as published, cut 2026-10-30 after both its regression
forms lost to the plain DNN under noise on one fold of hERG Ki and logD. Nine remain, which is
`LNL_METHODS` in `tests/experiments/noise/n43_noise_aware_training.py`. The outline now reads
nine; the three cuts stay named below it. No code change.

**29, five methods under clipping or eleven.** Closed 2026-12-16, no change to the code and no
cut. Her sentence: "HOW MANY TIMES MUST I SAY THE OUTLINE IS THE SOURCE OF TRUTH IN MOST CASES".
Her own audit page settles which five: section `#s6` of `~/Documents/ch7_noise_methods_audit.html`,
list 2, the methods that raised the top score only under censoring -- constant lift,
truncated-normal mean, censored EM, own lift, and delete clipped, the last marked "Added".
Winsorising is the sixth thing `n46` runs under clipping and is not one of the five: her list 1
holds it, because it raised the top score under other kinds of damaged label as well. The same
page records her taking the XGBoost accelerated-failure-time interval model off list 2, since the
only dataset where it raised the top also rose with no censoring, so the gain was the model.
`PAPER_3_OUTLINE.md` now names the five beside the count.

**30, the count-allowed hybrid search on QM9 and LogD.** 2026-12-16: "So there should be an
automatic check to see if by chance, the search already has a binary result, or a binary search
was done?" So before the count-allowed hybrid search runs, the two sets of representations are
compared, and when they are the same the binary search's result is reused instead of searching
again. Her name for the search over the 0/1 representations only, 2026-12-16: "binary search.
call it that".

What it is. `RESTRICTIONS` in `tests/experiments/cliffs/binary_hybrid.py` is `('bits',
'bits+counts')`, and `restricted_pool` keeps the binary representations for the first and the
binary plus the count ones for the second. `representation_kinds` decides each representation's
kind from its values, never its name. On QM9 and LogD no representation in the pool has count
values, so both restrictions keep the same list and the two searches return the same hybrid, stored
under the two names `HYBRID_REP_NAME` gives them, `hybrid_bits` and `hybrid_counts`. Nothing in
the code notices today.

**15, how the 60 per cent of fold-0 results is measured.** 2026-12-16, replacing the measure
entirely: "I don't fucking know / Better yet - choose some representative datasets, make sure
they're prioritised higher in the queue (again, the thesis ledger did a GREAT job of this) / make
sure those are filled for fold 0 before all else, then I'll make the cuts. The rest of the
experiments can keep going, it's more of a checkpoint of telling me to make the cuts and until they
are made, prioritise other datasets mkaing progress (especially ones low on the queue, this killed
me in the thesis) while you wait for me to manually decide ont he cuts".

So no percentage is counted. Three things instead:

- A named set of representative datasets runs fold 0 ahead of everything else. The set she has
  already agreed for this pause is the four of the similarity comparison -- hERG Ki, Caco-2, QM9
  and LogD (2026-12-14: "sure I like this", recorded in `NOISE_GRID_CUT_WALKTHROUGH.md`).
- When fold 0 of those four is in, the ledger tells her to make the cuts. It is a checkpoint, not a
  gate: nothing stops and no unit is held waiting for her.
- While she decides, the queue favours the datasets that have made least progress, which is the
  part she says cost her in the thesis.

The thesis ledger already does the priority part, in `default_priority` in
`tests/experiments/orchestrate/plan.py`: a dataset on its small-first list gets 10 plus its place on
that list, a dataset on its large-last list gets 300 plus its place, and everything else 100 plus its
molecule count over 100, lower running first. The experiments ledger
(`tests/experiments/papers/plan.py`) has no equivalent; `ledger.py set-priority` sets one by hand.
Nothing today favours the least-progressed dataset.

**16, whether an entry that raised the top score once can still be cut.** 2026-12-16: "i mean...
it can be cut but it should be flagged. I'm making the final cut decisions not a script. the script
is making recommendations". So an entry that once rose above the untreated score is not protected
from being cut, but every recommendation to cut one carries that fact beside it, and she makes the
call. Nothing is cut by a script.

This also settles what the review produces: recommendations, not cuts. The two tests in
`PAPER_3_NOISE_EXPERIMENTS.md` -- consistently poor, and similar to another entry -- rank and
explain; they do not decide.

**17, whether a gain smaller than refitting the same model counts.** 2026-12-16: "that means
something like a non-significant gain ... I am looking for significant gains, if possible / however,
on some small datasets the refit spread may be really high / again, nuance", and then "it's not a
hard rule, its a point of discussion if there's on nonsignificant gains / that is a good comparison
point / but again, stop trying to mathify everything".

So the refit spread is a comparison point, not a cutoff. No gain is accepted or rejected by it, and
no test is run on it (her standing rule against significance testing holds). Where a method's gain
is smaller than the spread of refitting the same model on the same data, that is said and discussed
with her, and the dataset's own spread is what it is compared against rather than one number for
everything -- the figures on record, 2.66 per cent for the DNN and 1.61 per cent for LightGBM, are
medians across datasets and hide the small-dataset case she names.

Her related point, already the first line of `PAPER_3_OUTLINE.md`: "Most reported gains are better
training, not noise removed." A gain and whether noise was removed are two readings, not one.

**18, the cutoff for the more-data list.** 2026-12-16: "this is not a valid question / after the
cutoff point where I make decisions, it should have suffiicent data". So the cutoff of 3 Paper 3
datasets is not hers and is not needed. `NOISE_GRID_MORE_DATA_NEEDED.md` was built on 2026-12-14
from the old results, by `step4_script_pages.py`, to mark items the old results were too thin to
judge. The noise grid runs fold 0 on every item, so by the pause where she makes the cuts the data
is there and no item qualifies for a more-data list on that basis. The list is not carried into the
pause.

**19, which results the cut review reads.** 2026-12-16: "yea so it should only look at new
results at this point, it's really concerning this is even coming up". So the review reads fold 0 of
today's code, from the current run, and nothing else. The old results are not read, not even where
the code has not changed since they were written. Anything a previous chat concluded from them is not evidence at this
pause. Her own cuts stand regardless of which results they were made on: asked whether
`conformal_bh`, cut 2026-12-14 on the old results, returns to be judged on new numbers, 2026-12-16:
"I said cut it, keep it cut".

**14 and the coefficient lists, 2026-12-16.** Opened from item 14 (Tanimoto and Dice as neighbor
distances) and widened by her: "I need to konw what the 8 are / and where these coefficients are
being used / And why those that are chosen were chosen / why the cuts happened / And if the outlines
(which are the source of truth going forward) are based on accurate information".

**Four lists exist, and they differ.**

- Finding a molecule's nearest neighbors, in the noise work and the kNN search: manhattan, cosine
  and minkowski p=0.5, and only manhattan and cosine on datasets over 5,000 molecules. The code
  refuses every other name on a feature space (`similarity_space._CDIST`). Tanimoto enters only
  through the fixed ECFP4 bit space `tanimoto_ecfp4`, never on a hybrid. **Her verdict 2026-12-16:
  "SETTLED".** Decided 2026-10-05 on f18, f34 and f38
  (`tests/experiments/framework/KNN_SEARCH_SPACE_RECORD.md`, axis 2). Reasons recorded there:
  euclidean won 0 of f18's 14 blocks and ranked last in 11; correlation duplicates cosine at 0.928
  to 0.983 of shared neighbors and won 0 of 30 groups on two datasets; minkowski p=0.5 was cut on
  the larger datasets for compute, and the record says "This is a compute cut, not an evidence cut".
  Dice, Tanimoto and soergel were in the candidate list and the decision rules on none of them;
  Dice won 0 of 7 blocks on hERG Ki and 2 of 7 on LogD, so it was not cut for being poor.
- Deciding whether two molecules are a cliff pair (`tests/experiments/cliffs/CLIFF_SETTINGS.json`,
  `coefficients`): manhattan, cosine, minkowski p=0.5, tanimoto, dice. **Her verdict 2026-12-16: not
  settled.** She asked on 2026-11-04 for "the coefficients used in my similarity research, which show
  the most promise?"; `AC_GRID_TEST_PLAN.md` gives TBD1 a candidate table of "-", so no table was
  produced and the five were signed off without one. The three come from the nearest-neighbor
  decision; Tanimoto and Dice come from the activity-cliff literature
  (`src/kirby/similarity/distance_config.py`: "what the activity-cliff literature uses, and the
  Geometry preprint varies them as well as the embedding"), not from any result of hers. Two errors
  in carrying the first list across, her words "that was a mistake": the dataset-size rule is gone,
  so all five run on every dataset; and Tanimoto and Dice apply to any 0/1 or count representation
  rather than only the fixed ECFP4 bits.
- The similarity experiments' distance matrices (`distance_config.DISTANCE_METRICS`): manhattan,
  euclidean, cosine, minkowski p=0.5, tanimoto_minmax, dice_minmax, with `KIRBY_DISTANCE_METRIC`
  defaulting to manhattan. The four are labelled "Same four as the KNN grid"; the two overlap forms
  were added 2026-11-02 with her approval. Euclidean stayed here after she cut it for finding
  neighbors.
- The 3 December comparison of the candidate hybrids
  (`tests/experiments/cliffs/hybrid_metric_scores.py`, through
  `tests/experiments/similarity_metrics/simeval.py`): tanimoto, dice, cosine, tversky and euclidean
  on 0/1 features; tanimoto, dice, cosine, soergel and euclidean on counts; cosine and euclidean
  otherwise. No decision of hers lies behind this list. It reports each candidate at its best
  coefficient, and soergel and tversky -- on none of her lists -- are the best for several
  candidates, while manhattan and minkowski p=0.5, which are on her list, were not run.

**What the outlines say.** `PAPER_3_OUTLINE.md` names a coefficient list once, in the
nearest-neighbor prediction paragraph: "Manhattan, cosine, Minkowski p=0.5; two of the three on the
larger datasets". That matches the first list exactly. The other three lists appear in neither
outline, including in the paragraph at lines 306 to 326 that reports the 3 December comparison's
numbers.

**The eight.** Her TBD2 list has eight entries and `PAPER_3_OUTLINE.md` line 202 calls them "the
eight hybrids". Three of the eight are not hybrids: the two base representations and ECFP4. The 3
December comparison scored twelve candidates, which is what the same outline's line 306 says, and
`hybrid_metric_scores.py` states the number "is not fixed at eight".

**6, the outlier-only condition. Her words, 2026-12-16: "okay then test it only with that
condition, whats the problem?"** So `outlier_only_p05` is added as a Paper 3 regression condition
(`PAPER3_KIND_ORDER` in `tests/experiments/papers/plan.py`) so the ledger runs it, and the formula
that needs it runs there and nowhere else.

What it is. Two conditions damage a 5 per cent share of molecules. `outlier_p05` moves every
training label and moves that 5 per cent much further. `outlier_only_p05` moves only that 5 per cent
and leaves every other label exactly as delivered. Measured 2026-09-23 on 2,000 Gaussian labels at
half their spread (`src/kirby/noise_spec.py`): the outlier-only form moved 208 of 2,000 labels
against 2,000 of 2,000, and the damaged molecules carried all of the squared error against 47.8 per
cent.

Why it was needed. `n45_detector_grading.py` records `predicted_auroc_wider`, a formula that
predicts from the size of the injected noise alone how well a detector should score, which the
measured score is then compared against. It assumes the molecules outside the damaged share kept
their original labels, and the outlier-only form is the only condition where that is true. n45 ran
the condition by hand because it had no place in the ledger.

**8 and 9, the three noise experiments the outline does not name. Her words, 2026-12-16: "okay then
delete them from the ledger".** n15 (a hybrid searched on clean labels against one searched on the
damaged labels), n20 (whether the cleaning has to come before the hybrid search) and n36 (which
molecules a lab should measure a second time) are deleted from the experiments ledger. They stay in
`noise_helpers.SINGLE_DATASET_EXPERIMENTS` and can still be run by hand.

Why they were there: the ledger's own comment said the Paper 3 experiments were the outline's
"Experiments to run" PLUS the noise experiments of HANDOFF_NOISE_RESTRUCTURE.md (in git history),
which carried all three. They came from that handoff, not from her. Her question when she saw that:
"okay then based on the chats, WHY did it end up in the experiments ledger?"

What the outline asks for in that area, and who produces it: "Repeat measurements on hERG IC$_{50}$"
under effect by dataset and feature space. n43, n45, n46 and n47 each build that dataset's replicate
groups and n45 loads its measurements, so the bullet has a producer without n36. The outline asks for
nothing n15 or n20 produces. n15 and n20's own finding was adopted as a rule inside the five: n43
states that fitting on spaces searched on the clean labels is ruled out, and the five search on each
pass's damaged labels.

The change: `PAPER3_EXPERIMENTS['noise']` in `tests/experiments/papers/plan.py` is now
`('n43', 'n44', 'n45', 'n46', 'n47')` instead of None, and `PAPER3_FULL_GRID_NOISE` reads that entry.
`tests/test_papers_ledger.py::test_noise_grid_pauses_after_fold_0` used n20 as its example of an
unpromoted noise unit and now checks that every Paper 3 noise unit is one of the five. 49 of the
file's tests pass; its meta-learner test segfaults inside LightGBM on this machine, on its own as
well, so not from this change.

**7, the classification grid (the other chat's item). Her instruction, 2026-12-16:** "Open item 7
will take some time, but it can be implemented as if all the classification noise types will be
there". So the implementation chat builds for every classification noise type and does not wait on
that item.

**10, `weighted_hybrid` in noise-aware training. Her words, 2026-12-16: "yes it should be tested".**
It stays as one of the five feature spaces n43 fits the nine noise-aware training methods on. The
number she was shown first, thesis-era QM9, plain network, held-out RMSE on fold 0, lower is better:
hybrid 0.3550, weighted_hybrid 0.3583, hybrid__general2 0.3618, base_1 0.3962. Her sentence of
2026-12-01, "let's add second hybrid to that list, for everything", had named hybrid__general2 and
not this one, which is why it was open.

**Euclidean stays in the similarity experiments' list. Her words, 2026-12-16: "euclidean should
stay in list 3".** So `distance_config.DISTANCE_METRICS` keeps manhattan, euclidean, cosine,
minkowski p=0.5, tanimoto_minmax and dice_minmax, and the fact that she cut euclidean for finding
neighbors does not carry across to it.

**The hybrid comparison uses the same coefficients as the cliff definition. Her words, 2026-12-16:
"okay so this needs to be the same as list 2", after "shouldn't this be the same as list 2" and
"Yes - it's the same question. Which formula measures how similar two molecules are."** So
`tests/experiments/cliffs/hybrid_metric_scores.py` stops taking its coefficients from
`tests/experiments/similarity_metrics/simeval.py`'s per-feature-kind lists and reads the cliff
coefficient setting instead. Two consequences she was told: the comparison re-runs once that setting
is decided, so every number it produced is provisional, including the ones written into
`PAPER_3_OUTLINE.md`'s entry with two tables and one row per candidate hybrid; and her five hybrids
were chosen from those numbers, so the choice of hybrids may change when it re-runs.

**Nothing else here is decided except the first list.** Her words, 2026-12-16: "stop writing stuff,
nothing has been decided except list 1". The first list she called "SETTLED". The cliff
coefficients, the similarity experiments' six and the 3 December comparison's list are all open.

Two things she said while this was being looked at, recorded as her words and not as decisions:
"those 4 cliff units - they need to be used to make list 2", and "this is what framework experiments
are for". Also, on what the cliff list should be judged by: "I recall defining a cliff in MANY ways
/ and one of the ways I would like to assess it is if you train with and without cliffs during noise
removal". `tests/experiments/cliffs/cliff_aware_cleanup.py` already computes that reading, written
from her own paragraph: one row is one cliff definition, carrying the score fitted on the training
labels as the loader gives them, on what the label-handling method returned, on what it returned with
the cliff molecules put back so it touched none of them, and a control sparing the same number of
non-cliff molecules. No noise is injected, and it has not run.

**20, the representations.** 2026-12-15: "top two bases". So `representations` becomes her TBD2
set with the first and second base representations as the code's `base_1` and `base_2`, which
`top_base_reps` computes per fold and per model. TBD2 itself she closed 2026-12-03, "Final set,
no more discussion": the two base representations, ecfp4, the similarity search on binary
features only, the general search on binary and count features for each of her two models, the
kNN search, and the general search over the whole pool for model 1.

**21, which molecules the activity gap is computed over.** 2026-12-15: "training only - wouldn't
anything else be considered data leakage?" So `definition_scope` stays `["per_fold"]`;
`whole_dataset` does not run.

**22, the SVM on MoleculeACE's flags.** 2026-12-15: "add it untuned". So `MODELS` in
`moleculeace_cliff_model.py` gains svm at its factory's default settings; the random forest and
LightGBM stay untuned as they are. Nothing in Papers 2 or 3 tunes a model.

**23, the held-out cliff rule.** 2026-12-15: "go with rule one". So `held_out_cliff_rule` stays
`["same_as_training"]`: a held-out molecule is a cliff molecule when it is similar to a training
molecule and their activities differ by more than the gap. Her reason for the question being
real at all: the old s04 and s12 runs used the other rule, which flags about 40 per cent of
held-out molecules where this one flags about 15.

**24, a potency difference of exactly 2.000.** 2026-12-15: "sure", to 456. So the strict
comparison in `cliff_rules._far` stands and `src/kirby/datasets/chembl_qsar.py` changes its
`delta >= ac_threshold` to a strict `>`, so its printed count agrees.

**25, the published cliff-prediction comparison.** 2026-12-15, on installing mmpdb: "shouldn't
install it? I fail to see how this is a blocking issue". So mmpdb is installed and the matched
molecular pair lists are built for her small-molecule datasets, which makes mmpdb a cliff
definition on every one of them rather than the three ChEMBL targets that ship pairs. The
published comparison points become Dablander et al. 2023 and Cuccarese 2026, both of which
classify pairs. GraphCliff, SemiMol, CheMeleon, MaskMol, MTPNet and ACtriplet are dropped as
comparison points: checked on the web 2026-12-15, every one of them predicts potency and is
graded against MoleculeACE's own flag, so none produces a cliff flag to compare against.

**26, MoleculeACE's 30 targets.** Decided by her 2026-12-03, "include it, all 30". Not an open
item. The 15 missing representation files are built by `build_moleculeace.py`, about 25 minutes.


---

# Items 5, 11 and 12, closed by the second chat

Copied from `OPEN_ITEMS_5_TO_14_DECISIONS.md`.

# Decisions on items 5 to 14 of OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md

One block per item, with her sentence and the date. Nothing here without her words.
To be merged into `OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md` later. Items 1 to 4 and the
"Decisions as she makes them" section of that file are another chat's and are not touched here.

**5, the noise condition `hetero_seen`.** 2026-12-16: "so then don't run it". So `hetero_seen`
runs in no Paper 3 experiment, and item 5 as written, which asked whether the three experiments
that do not run it should, does not arise.

What she was answering. `hetero_seen` adds Gaussian noise to every training label, with the noise
size on a molecule proportional to that molecule's heavy-atom count, so the thing setting the
noise size is something the features carry. It entered the code on 2026-09-25 (commit 6c0fe03c),
from a literature report of that date on noise mitigation organised by noise type, which asked for
two paired conditions: one whose noise size follows a feature the model can see, and one whose
noise size follows something the model cannot see. `hetero_seen` is the first of that pair and
`hetero_hidden` the second. `hetero_hidden` was cut on 2026-11-04 as a near-duplicate of
`outlier_p05`, both giving molecules random error widths, which is a reason about that one
condition and not about the pair. `hetero_seen` has never been run on any dataset
(`NOISE_GRID_MORE_DATA_NEEDED.md`, zero results; `NOISE_GRID_CUT_WALKTHROUGH.md` line 332,
"hetero_seen never ran"). It appears in no outline and nowhere in `thesis.tex`.

The quote this item rested on. `PAPER_3_NOISE_EXPERIMENTS.md` line 30 and `AC_GRID_TEST_PLAN.md`
line 1318 both record "Keep hetero_seen" in a column headed "Her words". She said on 2026-12-16
that she did not write it: "I didn't write anything, that was an internal note from you". The
other quotes in those two tables have not been checked against her messages.

Where `hetero_seen` is in the code, read 2026-12-16 (nothing changed; a later chat implements):
- `noise_helpers.PAPER3_CUT_CONDITIONS` holds the three conditions cut on 2026-11-04 and does not
  hold `hetero_seen`.
- `n43_noise_aware_training.py` line 787 and `n44_detect_and_clean.py` line 1064 each set
  `MODEL_ERROR_CONDITIONS = ('hetero_seen',)` and add it to their own condition list on a
  regression set.
- `tests/experiments/papers/plan.py` `PAPER3_KIND_ORDER` ends with `hetero_seen`, so the ledger
  gives `n43` and `n44` a `__hetero_seen` unit on every Paper 3 dataset.
- `tests/test_papers_ledger.py` line 521 asserts that unit exists for `n43` and `n44`.
- `noise_helpers.inject_condition` routes it to `inject_relative_train_labels`, which needs a
  heavy-atom count per molecule; `n43` and `n44` pass one, and `n45`, `n46` and `n47` do not.

**11, the second base representation as a place neighbors are looked up.** 2026-12-16: "cut it".
So `base_2` and `base_2_aug_uncapped` come out of `similarity_space.GROUP_SPACES['full_knn']`;
`GROUP_SPACES['fast_knn']`, the datasets over 5,000 molecules, already has neither. The seven that
stay on both: `base_1`, `base_1_aug_uncapped`, `hybrid`, `hybrid__general2`, `hybrid_similarity`,
`hybrid__distance1` and `forest_proximity`, plus `tanimoto_ecfp4` on the datasets of 5,000
molecules or fewer.

Her decision of 2026-10-05 (`KNN_SEARCH_SPACE_RECORD.md`, axis 1) set this list and is unchanged
otherwise: it kept nine of ten places on the smaller datasets, cutting the model's own matrix as
degenerate, and cut the second base representation, its augmented version, ECFP4 under Tanimoto
and the model's own matrix on the larger ones.

**12, `conformal_bh`.** 2026-12-16: "cut it properly, this should not be an open item. I said cut
it, so the impolementation should cut it", on her cut of 2026-12-14, "sure cut them all". So
`conformal_bh` is graded nowhere. The detect-and-clean experiment records the cut at
`n44_detect_and_clean.py` line 349 and the detector-grading experiment still grades it
(`n45_detector_grading.py` line 389).
