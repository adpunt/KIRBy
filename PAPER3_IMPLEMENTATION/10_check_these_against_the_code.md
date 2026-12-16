# Check these against the code you have already written

Written 2026-12-16 from Adelaide's answers in that session. Codex has already implemented Paper 3.
This file is a checklist against that implementation, not a new design. For each entry: what she
said, what the code should therefore do, and what to do if it does not.

Her instruction for this file, 2026-12-16: "the implementation from codex has already been done, so
you need to record my answers in a new document that gets sent to codex basically being like make
sure these things are implemented in this way, if they aren't fix them."

Nothing in this file is a decision unless her sentence is quoted beside it. Where no sentence of
hers is quoted, the entry says what it is waiting on and nothing is to be implemented.

---

## A. Settled by her. Check the code matches, fix it if it does not.

### A1. Cliff pairs are decided per fold, never across the whole dataset

Her words, asked 2026-11-04: "So doesn't it just need to be recomputed per fold? So there isn't a
dataset wide activity difference threshold?" Confirmed 2026-12-16: "I thought we went over this, is
it possible to decide them ahead of time without data leakage? I assume yes, but if not then let me
know."

The answer given to her, 2026-12-16: deciding cliff pairs ahead of time is NOT possible without
leakage. A hybrid's features are chosen using the labels. Computed over the whole dataset, the
similarity side of a hybrid cliff definition has read every molecule's label, held-out ones
included, and so has the activity-gap side. This is recorded in
`tests/experiments/cliffs/definitions.py:28-36`.

**What the code should do.** `definition_scope` in
`tests/experiments/cliffs/CLIFF_SETTINGS.json` is `["per_fold"]` and stays that way. The
`whole_dataset` value stays in `_candidates` and stays runnable, because her thesis runs used it and
rows carry `similarity_used_labels` and `definition_scope` so the two can be told apart. No Paper 3
unit runs `whole_dataset`.

**Checked 2026-12-16:** the setting file already holds `["per_fold"]`. Confirm no Paper 3 unit
overrides it.

### A2. The 30-target comparison against MoleculeACE's own flag runs on all 30

Her words: "include it, all 30".

**What the code should do.** `moleculeace_agreement.py` runs every one of the 30 targets. 15 of the
30 have a `sim_<target>.npz` under `/Volumes/seagate/moleculeace_reps/`; the other 15 are built by
`tests/experiments/similarity_metrics/build_moleculeace.py` from the 30 CSVs at
`/Volumes/seagate/moleculeace_benchmark/`. Those 15 hold 22,901 molecules in all, about 25 minutes
scaled by molecule count from 40.25 seconds at 615 molecules, and more on the largest targets
because the stored Tanimoto matrix grows with the square of the molecule count.

**If the code runs 15 targets, that is the fault to fix.** It is not blocked by
`decided_grid.json`; an earlier claim that it was is wrong.

### A3. Nothing is cut by a script

Her words, 2026-12-16: "i mean... it can be cut but it should be flagged. I'm making the final cut
decisions not a script. the script is making recommendations".

**What the code should do.** Every cut recommendation prints whether that entry ever rose above the
untreated score, and no script removes anything. Already recorded as item 16 in
`OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md`; repeated here because it constrains the review
code.

---

## B. She cannot answer without numbers. Build it so the number can be produced; decide nothing.

### B1. SVM on cliffs

Her words, 2026-12-16: "If it takes forever, no. If it has terrible cliff results, no. But I can't
answer that question without seeing numbers."

`tests/experiments/cliffs/moleculeace_cliff_model.py` fits random forest and LightGBM. SVM is a
candidate and is not in the list.

**What the code should do.** SVM is wired as a runnable option and is NOT added to the default run.
What she needs before she decides: SVM's fit time on one target, and its cliff score beside random
forest's and LightGBM's on the same target. No timing and no score for SVM exists today.

**Do not add SVM to the standing run list. Do not drop it either.**

### B2. The pair-classifier sweep, started 2026-12-16 and handed to you mid-run

Her words, 2026-11-28: "lets test these. That's what the next interactive session shuold test, try
differnet models (ideally using the onfiugrations mentioned in papers), use the respective datasets.
This is its own sweep. The best will go forward to be used in the paper 3 experiments". Her words,
2026-12-16, on why it was started ahead of everything else: "bc that's the case I care the most
abuot".

`tests/experiments/cliffs/cliff_classifier_sweep.py` was started on 2026-12-16 inside an `srun`
session on arc, partition `short`, 16 cpus, 64G, 11:59:00. Her data was copied to the server that
day. The command running is

```
python tests/experiments/cliffs/cliff_classifier_sweep.py \
    --data-dir /data/stat-ecr/scat9264/moleculeace_benchmark \
    --rep-dir /data/stat-ecr/scat9264/moleculeace_reps \
    --output /data/stat-ecr/scat9264/results/cliff_pair_sweep
```

It printed `30 target(s)` and began on `CHEMBL1862_Ki`, 794 molecules, 9 representations, 20,234
pairs over 635 molecules. All six sweep settings are `"all"` in `CLIFF_SETTINGS.json`, so it covers
every classifier kind, both potency cutoffs, both label rules, all three pair inputs, all six
registry models and both training scopes.

**What you have to check when it stops.**

1. How many of the 30 targets were refused. `_load_target` refuses a target with no
   `sim_<target>.npz`, with a message naming `build_moleculeace.py`, and the sweep carries on.
   `/Volumes/seagate/moleculeace_reps` held 15 of the 30 on 2026-12-16, so up to 15 refusals are
   expected. Report the number and the names, do not rebuild anything.
2. Whether it finished inside the 11:59:00 wall clock. Its rows are appended to
   `cliff_classifier_sweep.partial.jsonl` in the output directory as they are produced, and
   `cliff_run_progress.py` reads that file, so a session that was cut off can be resumed rather than
   restarted.
3. The `summarise` output, which carries `matthews_lowest_target`, `matthews_median_target` and
   `matthews_highest_target` per classifier with no average over targets. Her instruction behind
   that shape, 2026-11-28: "I would only in practice use the BEST one".

**The one thing to put in front of her first.** Every score is split by `held_out_group`:
`both_seen`, `one_seen` and `neither_seen`, which say how many of a pair's two molecules were among
the fold's training molecules. `neither_seen` is the only group with no leakage, and the published
accuracies of 80 to 90 per cent came from scoring mostly on `both_seen`. The comparison between
those three groups is the result, not the headline accuracy.

**What this sweep is not for.** It has no coefficient axis. Its axes are the classifier kinds, the
potency cutoffs, the label rules, the pair inputs, the models and the training scope, and its cliff
label comes from the potency difference and MoleculeACE's own `cliff_mol` flag. No row can be
attributed to tanimoto, cosine or any other coefficient, so it settles nothing about the coefficient
lists in C. She was told this before it was started and started it anyway, as its own result.

---

## C. Open. No sentence of hers. Do not implement a value.

Each of these has a value sitting in the code that nobody chose. Leave the value where it is, do not
narrow it further, and do not treat it as decided.

### C1. Which representations the cliff work uses

`representations` in `CLIFF_SETTINGS.json` currently holds seven: `base_1`, `base_2`, `ecfp4`,
`hybrid_bits__similarity`, `hybrid_counts`, `hybrid__distance1`, `hybrid`. Her TBD2 set is two base
representations, ecfp4 and five hybrids, and `PAPER_3_OUTLINE.md:202` calls them "the eight
hybrids", of which three are not hybrids. Whether the cliff list is that set is not recorded.

### C2. How a held-out molecule is called a cliff molecule

`held_out_cliff_rule` is `["same_as_training"]`. The other candidate is
`two_similar_training_molecules`, which is her thesis's rule.

Her reply 2026-12-16: "I mean I assume yes, is there a reason it wouldn't be?"

The reason it is not automatic: the two rules label a different share of molecules as cliff
molecules, and the thesis rule is looser. Measured, share of held-out molecules called cliff
molecules per fold (`THESIS_OUTLINE.md:2270`): logd 39.1 to 44.5 per cent, herg 38 to 46 per cent,
caco2 28 to 33 per cent, herg_ki 19 to 27 per cent. Keeping the thesis rule changes thesis text
only. Applying the training rule to held-out molecules needs s04 and s12 re-run.

**She has not chosen. `same_as_training` stays in the file; it is not her decision and must not be
written up as one.**

### A4. The potency difference of exactly 2.000 counts as a cliff — DECIDED

Her word, 2026-12-16: **"in"**, asked whether a pair whose potencies differ by exactly 2.000 is a
cliff pair, after being shown what the literature does.

What the literature does: Dablander et al. 2023, the paper her matched-pair definition comes from,
calls a pair an activity cliff when the two potencies differ by AT LEAST a factor of 100. A factor
of 100 is 2 log units, so a pair at exactly 2.000 is in. Below a factor of 10 is a non-cliff and in
between is a half-cliff. The wider cliff literature uses "at least two orders of magnitude" as well.

**The code change.** `cliff_rules._far` at `tests/experiments/noise/cliff_rules.py:1618` is

```python
def _far(gap, cutoff):
    m = gap > cutoff
```

and becomes `m = gap >= cutoff`. Every gap cutoff in the study goes through this one function, so
this is the only place to change.

**What it fixes.** On `chembl_qsar_d2`, 6,333 molecules, all 35,484 pairs arrive. Four pairs sit at
exactly 2.000. The dataset's own loader keeps them and counts 460 cliffs; `_far` threw them out and
counted 456, so the same dataset reported two different numbers. After the change both say 460.

**Check every count already written down against this.** Any cliff count produced before this change
used the strict test and may be low. `AC_GRID_TEST_PLAN.md:1106` recorded this as "Open, and not
decided"; that section is now closed.

### C4. The three published models' cliff flags

`definition_agreement.py:78` names `('graphcliff', 'semimol', 'foundation_model_2025')` and reads a
per-molecule flag from `/Volumes/seagate/external_cliff_flags/<source>__<dataset>.json`, matched by
SMILES, never by molecule order. A molecule the dataset has and the file does not is left out and
counted, not treated as a non-cliff.

Her reply 2026-12-16: "again, I could have sworn we discussed this".

What it is blocked on is files, not a setting. No flag file exists for any of the three; checked
2026-12-16, the folder `/Volumes/seagate/external_cliff_flags` does not exist. Obtaining those three
models' per-molecule predictions on her datasets is not a run of her code and no part of this repo
does it.

**The code is already correct and needs no change. The comparison records "missing" and writes no
row until a file appears. Which datasets, if any, is hers.**

### C5. Which distance measures decide whether two molecules are a cliff pair

`coefficients` in `CLIFF_SETTINGS.json` is `null`, and the five signed off elsewhere are manhattan,
cosine, minkowski p=0.5, tanimoto and dice.

Her verdict 2026-12-16: **not settled**. She asked on 2026-11-04 for "the coefficients used in my
similarity research, which show the most promise?"; `AC_GRID_TEST_PLAN.md` gives that a candidate
table of "-", so no table was ever produced.

Two errors in carrying the nearest-neighbour list across, her words "that was a mistake":

1. The dataset-size rule is gone, so all five run on every dataset. In the nearest-neighbour
   decision, minkowski p=0.5 does not run above 5,000 molecules.
2. Tanimoto and Dice apply to any 0/1 or count representation here, rather than only the fixed
   ECFP4 bit space.

**Both are faults. Do not fix them by picking a list. Report them and leave `coefficients` null, so
the unit refuses to start and says which setting it waited for.**

### C6. The list the 3 December hybrid comparison reads

`tests/experiments/cliffs/hybrid_metric_scores.py`, through
`tests/experiments/similarity_metrics/simeval.py`, reads three tables: tanimoto, dice, cosine,
tversky and euclidean on 0/1 features; tanimoto, dice, cosine, soergel and euclidean on counts;
cosine and euclidean otherwise. No decision of hers lies behind this list. Soergel and tversky are
on none of her lists and are the best coefficient for several candidates; manhattan and minkowski
p=0.5, which are on her list, were not run.

**The change, unwritten: `hybrid_metric_scores.py` stops reading simeval's three tables and reads
the cliff coefficient setting of C5 instead.** It cannot be written until C5 is settled.

Two consequences, recorded and not addressed: the 3 December comparison re-runs once C5 is decided,
so every number it produced is provisional including the ones already in `PAPER_3_OUTLINE.md`; and
her five hybrids were chosen from those numbers, so the hybrid choice may change too.

### A5. Tanimoto and Dice get a binary hybrid to run on — DECIDED

Her words, 2026-12-16: asked whether it would be of use to have binary coefficients on binary
hybrids in the noise grid, **"yea that should 100% be added"**.

**The fault this closes (item 14).** In the noise grid Tanimoto runs on one hardcoded space,
`tanimoto_ecfp4` (`similarity_space.TANIMOTO_SPACE`), and Dice runs nowhere. Every other space is a
feature space, and `_CDIST_KW` admits manhattan, cosine and minkowski p=0.5 only. So no hybrid of
hers has ever had a Tanimoto or Dice neighbour list.

**Why a binary hybrid is the fix and nothing else is.** Tanimoto, Dice, Tversky and Soergel are
defined only on features that are 0/1 or counts. A searched hybrid mixes binary fingerprints with
embeddings and descriptors, so it comes out continuous and those four cannot run on it. The same
search handed only the dataset's 0/1 representations returns a 0/1 hybrid, because building a hybrid
is column selection and concatenation (`kirby.hybrid._build_from_selection`) and
`kirby.scaling.FeatureScaler` leaves a 0/1 feature alone. This is already built for the cliff work in
`tests/experiments/cliffs/binary_hybrid.py` and the two it produces are named `hybrid_bits` (0/1,
binary coefficients apply, Tversky included) and `hybrid_counts` (counts, count coefficients apply,
Soergel included).

**What the noise code has to gain.** A space where neighbours are found on the binary hybrid, with
Tanimoto and Dice as its distances, built the same way `tanimoto_ecfp4` is rather than through
`feature_distance`. Soergel equals Tanimoto exactly on 0/1 features, proven in simeval's selftest,
so it belongs on the count hybrid only.

**So the role of the restricted hybrids in the noise grid is `neighbors`.** That is what
`KIRBY_NOISE_HYBRID_ROLES` (`tests/experiments/noise/similarity_space.py:151`) is for, and it was
empty, which is why all three were skipped. Whether they are ALSO model inputs is C7 below and is
still open.

**Check the names.** `binary_hybrid.HYBRID_REP_NAME` gives `hybrid_bits` and `hybrid_counts`.
`CLIFF_SETTINGS.json` listed `hybrid_bits__similarity`, a name nothing produces; corrected to
`hybrid_bits` on 2026-12-16 and `cliffs/_smoke_definitions.py` passes, 1,188 definitions. The noise
side still spells it `hybrid_bits__similarity` in `similarity_space.hybrid_roles`,
`noise_helpers.py:2581` and `papers/ledger.py:487`. Those three have to agree with the cliff
side on one spelling.

### C7. Three of her TBD2 hybrids the noise code cannot reach

`hybrid_bits__similarity` and the two `hybrid_counts__<model>` cannot be reached from
`tests/experiments/noise/`. Also undecided: whether each is a space where neighbours are found, an
input of a configuration, or both.

### C8. Tanimoto and Dice as neighbour distances

Item 14, unfixed in the code. Tanimoto reaches the fixed ECFP4 bit space `tanimoto_ecfp4` only;
`similarity_space._CDIST` refuses every other name on a feature space. Dice reaches nothing.

Her verdict on the nearest-neighbour list itself, 2026-12-16: **"SETTLED"** — manhattan, cosine and
minkowski p=0.5, and only manhattan and cosine above 5,000 molecules. So the question is not which
distances find neighbours. It is whether Tanimoto and Dice get a route onto a hybrid at all, which
has no answer.

### C9. How many hours each job asks the cluster for

`queue_ledgers.py` asks three shapes per cluster: `medium,long` at 47:59:00 and 23:59:00, and
`short` at 11:59:00, taking the full wall unless a shorter one starts more than 6 hours sooner
(`PREFER_LONG_H`).

Her words, 2026-12-16: "48 hours is not necessary either, you need to do more research into long
partition and queue times. Don't limit yourself here. Be aware the longer the time request, the
longer the queue, but that level of compute might come in handy."

The Oxford ARC user guide gives the long partition a default limit of one day and says a longer
`--time` must be set explicitly, but publishes no maximum for `short`, `medium` or `long`, so the
ceiling has to be read off the clusters themselves. **Not read off yet.**

### C10. MOVED — see section E below

Closed 2026-12-16. The search setting the noise experiments run is no longer an open choice between
pruned and fast: a per-dataset reduced space replaces it. Section E holds the decision and the work.

---

## D. One standing instruction that is not an open item

Item 7, the classification noise grid. Her instruction 2026-12-16: "Open item 7 will take some time,
but it can be implemented as if all the classification noise types will be there". So the
implementation builds for every classification noise type and waits on nothing.

Seven classification noise types exist as of 2026-12-16:
`CLASSIFICATION_STRATEGIES` in `src/kirby/noise_spec.py:134` holds six -- `uniform`,
`class_imbalance`, `binary_asymmetric`, `instance_noise`, `class_dependent`, `confusion_directed` --
and `ALL_CLASSIFICATION_STRATEGIES` adds `grouped_flip`, built 2026-12-16 as the classification
parallel of the grouped regression condition.

Two things about `grouped_flip` the implementation has to carry:

1. It lives in `github.com/adpunt/noise_inject.git`, which `setup.sh:373` clones into
   `src/noise_inject` and pulls on every setup. **It has not been pushed.** Until it is, the server
   has no `grouped_flip`.
2. Classification labels are now flipped ONCE over the whole label column, before the folds are
   made, and the flip rate is calibrated on the whole column too. Her approval, 2026-12-16: "can you
   not pre-flip the labels? Is that data leakage? I assume not if you're flipping by class anyways",
   then "yes". Before this, each fold calibrated its own rate: measured on 395 molecules in 40
   families over five scaffold-aware folds, 24 of 1,580 molecule-and-fold pairs disagreed for
   `grouped_flip` and 3 of 1,580 for `binary_asymmetric`. With one whole-column rate, 0 of 1,580
   disagree in every condition.

A grouped flip has a ceiling, because each scaffold family is mislabelled toward one class: the most
it can move is roughly half the share of molecules the chosen families cover. Measured on 878
molecules in 60 families -- family share 0.2 reaches at most 0.097 of labels, 0.5 reaches 0.244, 0.9
reaches 0.439. Her choice of family share, 2026-12-16, asked whether to test several or whether half
was enough: **"okay then half"**, so 0.5.

---

## E. NEW WORK, decided 2026-12-16: the per-dataset reduced search

This replaces the entry at C10 above. It is the largest thing in this file and nothing in the code
does it yet.

### E1. Full stops being a production search

Her words, 2026-12-16, asked whether full should run at all or only as the comparison:
**"Okay great let's do that then"**, to keeping full to the comparison table and running pruned as
the main search.

**What this changes.** `experiments_search` is `pruned` (her "yea I need pruned", 2026-12-16) and
stays so. Full runs on the datasets the Paper 2 comparison table needs and nowhere else. The table
already has 15 datasets on fold 0, 13 of them with all five folds finished, which is enough to
publish the claim.

**The claim the table supports, from `PAPER_2_OUTLINE.md:121`:** pruned returns full's own winning
configuration -- the same importance method, allocation method, internal evaluator and
representation count -- in 222 of the 240 dataset, model and budget cells, for roughly two thirds of
full's compute, and where it differs the shortfall never exceeds 0.7 per cent.

**A warning about hours.** The papers ledger records `seconds` as wall clock around the whole unit
(`papers/ledger.py:541`), which includes loading data and building representations, not search
compute. The three searches share one cache by symlink (`prepare_cache`, `papers/ledger.py:259`) and
representations are not in `FRESH_CACHE_ENTRIES` at line 61, so whichever search ran first on a
dataset paid to build them. A per-fold wall-clock table built from the ledger therefore cannot
compare the three searches, and on 2026-12-16 one such table appeared to show pruned costing more
than full on `cdr_flexibility_h3`, 1.95 h against 0.95 h. That is the representation build, not
pruning. Pruned searches full's own space and deletes as it goes, so it cannot cost more. The Paper 2
table's compute column is the right measure: the summed fit time of every configuration the fold
evaluated, as a percentage of full's.

### E2. The per-dataset reduced search, which the noise and cliff searches use

Her words, 2026-12-16: "based on a set of input hybrid searches (I'll input the search results across
budgets for the top two models) / Run some kind of pruning step (inspired by the pruning I already
have) ... / Create a custom fast search for that dataset for these additional searches", and
"I need a way to define this clearly that is okay for publication / I did this manually with my
thesis / But I want to be able to look at the results like pruning and say hey, these things dont
need to be searched, let's not search them for this dataset bc it's a waste of time".

**Why it is needed, with the count.** Across the five noise experiments a regression dataset carries
226 damaged-label versions -- 49 + 49 + 40 + 44 + 44 from
`scratchpad/paper3_grid_counts/paper3_counts.csv` -- and 369 for herg. The rule is that each pass
searches on that pass's own damaged labels, so that is 226 searches per fold. At `herg_ki`'s measured
rate a pruned search is not affordable 226 times over.

**What it reads.** That dataset's own finished search: every configuration scored, both decided
models, every budget. Nothing is refitted. The configurations are already in the result database with
their fold scores and their seconds.

**What it does.** Per axis separately -- importance method, allocation method, internal evaluator,
representation count -- drop the values that never reach within a cutoff of the best score at any
budget. What survives is that dataset's reduced space, and the noise and cliff searches run in it.

**Where the cutoff comes from: a framework experiment, not a guess.** It follows
`tests/experiments/framework/F33_PRUNING_PROCEDURE.md`, the procedure by which her existing pruning
schedule was established, with one difference: F33's step 1 is the only step that costs compute, and
the finished full search IS step 1. Steps 2 to 5 replay stored results and refit nothing. So the
cutoff sweep is free.

What each step becomes here:

- **Step 2, what an unpruned search returns.** Per model and budget, the winning configuration on
  the mean of its fold scores. These are what any cutoff has to keep reachable.
- **Step 3, the sweep.** For each candidate cutoff, delete the axis values that cutoff deletes,
  re-rank the stored configurations inside what survives, and report per dataset: which values it
  deletes by name, how many of the step-2 winners are no longer reachable, and for each one lost the
  winner's fold mean and the best survivor's fold mean in that dataset's own metric with the
  difference. Never a mean across datasets.
- **Step 4, per model.** The same sweep applied to one model at a time, because a per-model setting
  needs per-model evidence. Mark a cell trivial when the model's unpruned best already sat inside the
  surviving space -- that cell proves nothing.
- **Step 5, read the answer off the sweep.** The largest cutoff that passes on every non-trivial
  dataset, ordered by what it saves. "Fails at every value" and "never had a chance to fail" print
  the same and mean the opposite.

**The two numbers that decide it** are the two the Paper 2 table already uses: the drop against
full's best, and the share of full's gain over the best single representation that the reduced space
keeps.

**The open setting this narrows, and its candidate values.** The setting is the cutoff. Its
candidates are whatever the sweep covers; F33's own shipped values are N of the best 3 and a
threshold of 0.15 at 255 groups, and its swept ranges are N in 1 to 4 and the threshold in 0.05 to
0.50. No value is chosen here. The experiment ends in a table whose rows are candidate cutoffs and
whose column is the drop, and she picks.

**Rules carried over from F33 and not optional.** Every dataset with a complete representation pool
goes in; cutting one needs a stated reason -- degenerate, broken or undefined. Never a mean across
datasets. Always print the raw pair of scores in the dataset's own metric before any percentage.
Count how many groups the ranking fold can actually separate, because a fold whose scores are nearly
all tied ranks by list order and that looks identical to a rule being unsafe.

### E3. What the paper says

One paragraph, pointing back at the Paper 2 search-setting table. Full and pruned ran once per
dataset as the comparison. Every search after that -- the noise conditions and the cliff work --
ran in a per-dataset reduced space derived from that dataset's own full search, with the reduction
rule fixed by the cutoff experiment and reported with the same two numbers as the other searches.

The table in `PAPER_2_OUTLINE.md:103` gains columns for the reduced search beside fast's and
pruned's: its compute as a percentage of full's, its drop, and its keeps.

---

## A5 addendum, found 2026-12-16: the binary hybrid must not be z-scored

A defect that would make A5 silently meaningless, recorded in
`tests/experiments/framework/KNN_SEARCH_SPACE_RECORD.md` under "Not reached by this decision":

> The noise suite cannot reach these by adding dice or tanimoto to its feature-space distances,
> because it z-scores every matrix first (`n07_remediation.py:1629-1631`, and
> `similarity_space.py:662-667` requires it). A z-scored bit is a signed number, so there is no set
> to intersect.

So a binary hybrid handed to the noise grid through the ordinary feature-space route arrives
z-scored, every 0 and 1 becomes a signed number, and Tanimoto computed on it is not Tanimoto. It
would not raise; it would return a number.

**What this means for the work.** The binary hybrid's neighbour lists are built on the raw 0/1
matrix, the way `tanimoto_ecfp4` already is -- `similarity_space.py` keeps that space outside
`feature_distance` for exactly this reason, and `neighbour_lists` has its own Tanimoto branch.
A new space must take that branch, never the z-scored one. `kirby.scaling.FeatureScaler` leaves a
0/1 feature alone when the hybrid is assembled (`cliffs/binary_hybrid.py` relies on this), but the
noise suite's own standardising step is separate and comes after.

**The check that proves it is right.** On the assembled matrix, assert every value is 0 or 1 before
any distance is taken, the way `binary_hybrid.require_kind` does, and raise rather than work
around it. The cliff side already does this: "the kind is read from the ASSEMBLED matrix, never
assumed from the inputs, and a hybrid built from binary inputs that does not come back binary
raises instead of being worked around."

**The related open item this touches.** The same record leaves one question open and it is hers:
"OPEN, not decided: whether a base representation should ever be passed raw." A5 answers it for
the binary hybrid only. Whether `base_1` is ever handed to a distance unstandardised is still open.
