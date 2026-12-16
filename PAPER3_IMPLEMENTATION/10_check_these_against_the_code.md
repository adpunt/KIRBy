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
rows carry `similarity_used_labels` and `scope` -- that spelling, not `definition_scope`, which is
the setting's name -- so the two can be told apart. No Paper 3
unit runs `whole_dataset`.

**Checked 2026-12-16:** the setting file already holds `["per_fold"]`. Confirm no Paper 3 unit
overrides it.

### A2. The 30-target comparison against MoleculeACE's own flag runs on all 30

Her words: "include it, all 30".

**What the code should do.** `moleculeace_agreement.py` runs every one of the 30 targets.

**Re-checked 2026-12-16: all 30 `sim_<target>.npz` files now exist** under
`/Volumes/seagate/moleculeace_reps/`. Only 15 did earlier that day;
`tests/experiments/similarity_metrics/build_moleculeace.py` was run over the 30 CSVs at
`/Volumes/seagate/moleculeace_benchmark/` and built all 30 with no failures, in about 35 minutes.
The targets run 615 to 3,657 molecules, 48,714 in all. No target is now refused for a missing
representation file.

**If the code runs 15 targets, that is the fault to fix.** It is not blocked by
`decided_grid.json`; an earlier claim that it was is wrong.

### A3. Nothing is cut by a script

Her words, 2026-12-16: "i mean... it can be cut but it should be flagged. I'm making the final cut
decisions not a script. the script is making recommendations".

**What the code should do.** Every cut recommendation prints whether that entry ever rose above the
untreated score, and no script removes anything. Already recorded as item 16 in
`OPEN_ITEMS_BEFORE_IMPLEMENTATION_2026-12-15.md`; repeated here because it constrains the review
code.

### A6. The published cliff models: six dropped, two kept, mmpdb installed

Settled by her on 2026-12-15. Nothing here is open.

**What she was shown.** Eight papers, one line each, on what each one predicts and what it ships:
GraphCliff, SemiMol, CheMeleon (the "2025 foundation-model paper"), MaskMol, MTPNet, ACtriplet,
Dablander 2023 and Cuccarese 2026.

**The finding that decided it.** Six of the eight predict potency and are graded against
MoleculeACE's own cliff flag. They never decide what counts as a cliff, so not one of them produces
a per-molecule cliff flag to compare her definitions against. Only Dablander 2023 and Cuccarese 2026
classify whether a PAIR of molecules is a cliff, and both need a list of molecule pairs differing by
one small chemical change.

**Her words, 2026-12-15**, when told that building those pair lists needs mmpdb and mmpdb is not
installed: "the tool that builds it isn't installed. - shouldn't install it? / I fail to see how
this is a blocking issue", and then, when told the next chat would measure its cost first: "the next
chat? that's just implementation".

**The decision, in full.**

- GraphCliff, SemiMol, CheMeleon, MaskMol, MTPNet and ACtriplet are **dropped**. They predict
  potency, not cliffs.
- Dablander 2023 and Cuccarese 2026 are the **published comparison points**. Both publish code.
- **Install mmpdb** and build the matched-pair lists for her small-molecule datasets. The repo has
  pairs for three ChEMBL targets only today, because mmpdb is not installed.
- Two things follow from that install, and both are wanted: mmpdb becomes a real cliff definition on
  every small-molecule dataset instead of three, and the two kept papers become usable.

**This is implementation, not a question.** Do not measure the cost first and report back; install
it, build the lists, run it. Her sentence above says so.

**⛔ CORRECTION, 2026-12-16. An earlier version of this entry said the code still names the three
dropped models. It does not.** `definition_agreement.EXTERNAL_SOURCES` is `()`, emptied by the
implementation commit `ab60be32`; it held `('graphcliff', 'semimol', 'foundation_model_2025')` when
the cliffs category was first written in `4a5f49f9`. Those three names now survive only as an
example inside a docstring. **Nothing has to be removed.**

**What does still have to change** is what the comparison reads. `definition_agreement.py` reads a
per-molecule flag from
`/Volumes/seagate/external_cliff_flags/<source>__<dataset>.json`, matched by SMILES and never by
molecule order. Checked 2026-12-16: that folder does not exist, so no flag file exists for
any source. The format it expects is a per-molecule flag, and neither of the two she kept produces
one: Dablander and Cuccarese label a pair,
not a molecule, so the comparison reads pair labels and the per-molecule flag path does not apply
to them. How a pair label is compared against her own per-molecule definitions is a code question,
and the answer is not to collapse one into the other silently -- if it cannot be done without a
choice that changes a number, say so and stop. Put Dablander 2023 and Cuccarese 2026 into
`EXTERNAL_SOURCES`, which is empty today.


### A7. The 30 MoleculeACE targets are searched with svm and rf

Settled by her on 2026-12-16 after the comparison was run. `moleculeace_models` in
`CLIFF_SETTINGS.json` was null and the code refused to start without two names: every dataset of
hers has two downstream models recorded in `tests/experiments/decided_grid.json`, chosen from that
dataset's own search, and the 30 MoleculeACE targets never had such a search.

**Her words on how to settle it**, 2026-12-16: "Neither you nor I can answer this question, that
requires testing. Local should be fine. dnn, svm, rf, and lightgbm for each of the 30, see which are
the best two, but also track timing. if SVM has a 0.0001 gain and takes 20x as long, don't pick it",
and "But it is essential that I kkonw which models work for each".

**What was run.** `tests/experiments/cliffs/moleculeace_model_choice.py`, locally, on all 30
targets: each of the four models fitted on ecfp4 over her scaffold-grouped folds, seed 42, with a
score per fold and the seconds one fit took. It searches nothing -- a hybrid search would change the
features per model and the comparison would stop being of models.

Lowest rmse on its own target: svm on 21 of 30 and second on 7, rf best on 4 and second on 17,
lightgbm 4 and 6, dnn 1 and 0. Median seconds for one fit, summed over the 30: lightgbm 5.9, rf 8.1,
svm 31.8, dnn 34.2. Her rule against paying a large multiple of the time for no score does not bite
at these costs.

**Her answer:** "okay then svm and rf". Written into `CLIFF_SETTINGS.json` with the numbers beside
it.

**She asked first whether the pair has to be the same for all 30.** It does as the code stands: the
setting holds one list and `decided_grid` applies it to anything named `moleculeace_*`. Per target
would also mean choosing each target's two models from the same test-fold scores that are then
reported, which her own datasets do not do -- theirs come from a search on training folds. If per
target is ever wanted it is a different run, on training folds, and a code change.

---

## B. She cannot answer without numbers. Build it so the number can be produced; decide nothing.

### B1. SVM on cliffs — NOT AN OPEN ITEM. An earlier reading of this file was wrong.

Her words, 2026-12-16: "If it takes forever, no. If it has terrible cliff results, no. But I can't
answer that question without seeing numbers."

**Corrected 2026-12-16 by opening the file.** `tests/experiments/cliffs/moleculeace_cliff_model.py`
fits `('rf', 'lightgbm', 'svm')`. SVM is already there. The earlier entry here said it was absent;
that came from the comment directly above the list, which still says "Both are in the suite's own
registry" and "the point of two", written before SVM was added and never updated.

**What the code should do.** Nothing about SVM. The comment above the model list is stale and may be
corrected to say three.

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
   **Re-checked 2026-12-16: all 30 files now exist, so no refusal is expected.** The sweep was
   started earlier that day, when only 15 did, so its own run may still show up to 15 refusals.
   Report the number and the names; nothing needs rebuilding.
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

**⛔ C1, C2, C5 and C6 are being worked in a separate chat that is still open as of 2026-12-16
evening. Do not touch those four. Do not pick a value for any of them, do not edit
`CLIFF_SETTINGS.json`, `distance_config.py`, `simeval.py` or `hybrid_metric_scores.py`, and do not
write any of them up as decided. Each one's own status line below says where it stands.** Everything
else in this file is yours.

Each of these has a value sitting in the code that nobody chose. Leave the value where it is, do not
narrow it further, and do not treat it as decided.

### C1. Which representations the cliff work uses

`representations` in `CLIFF_SETTINGS.json` currently holds seven: `base_1`, `base_2`, `ecfp4`,
`hybrid_bits`, `hybrid_counts`, `hybrid__distance1`, `hybrid`. (It read `hybrid_bits__similarity`
until 2026-12-16; see the name check in A5.) Her TBD2 set is two base
representations, ecfp4 and five hybrids, and `PAPER_3_OUTLINE.md:202` calls them "the eight
hybrids", of which three are not hybrids. Whether the cliff list is that set is not recorded.

The one name that differs is `hybrid__general2`, the second model's general hybrid. It is in her
TBD2 set and in both cliff model-input settings, and not in this representation list. Her sentence
of 2026-12-01 was "let's add second hybrid to that list, for everything", which is why it reached
the other lists.

**STATUS 2026-12-16: CLOSED by her. Shown the mismatch and the quote, her answer was "leave the
goddamn lists alone and move on". The seven stay as they are. Do not add `hybrid__general2` and do
not reopen this.**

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

**STATUS 2026-12-16: in progress in the other chat, numbers being produced now.** The shares above
come from `THESIS_OUTLINE.md` and are the looser rule only; no run has ever produced both shares
side by side. `held_out_cliff_rule` was widened to `["two_similar_training_molecules",
"same_as_training"]` in `tests/experiments/framework/f42_cliff_coefficient_candidates.json` — the
f42 run settings file, NOT `CLIFF_SETTINGS.json`, which is untouched — so one
`error_by_cliff_status` run reports the cliff share under each rule. That run is going on arc now.
**Leave `CLIFF_SETTINGS.json` alone.**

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

### C4. CLOSED — see A6

The comparison against published cliff models was settled on 2026-12-15, before this file existed.
It is not open and it is not blocked. Section A6 holds the decision and the work.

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

**STATUS 2026-12-16: in progress in the other chat. Four ways of judging a coefficient at the cliff
task were identified; two have produced numbers and two are running.**

1. *Do the coefficients duplicate each other.* **Done.** Computed from the per-molecule flags the
   f42 `cliff_sets` run already wrote on `/Volumes/seagate/kirby_f42/cliff_sets/`. Fourteen of the
   78 coefficient pairs flag 90 per cent or more of the same molecules on all three datasets.
   braycurtis against tanimoto is 100 per cent on all three. The overlaps do not chain: braycurtis
   and tanimoto are 100 per cent and braycurtis and tversky are 99 per cent, while tanimoto and
   tversky are 54, 63 and 70 per cent, so a coefficient is only a duplicate of the one it is paired
   with directly.
2. *Does each coefficient's flag match the published cliff flags.* **Done.** `definition_agreement`
   was run on `herg_ki`, `caco2` and `logd`, fold 0, against the f42 settings file, writing 31,910,
   32,918 and 30,902 rows to `/Volumes/seagate/kirby_f42/definition_agreement/`. Read per
   coefficient as the median Matthews correlation across that coefficient's definitions against
   MoleculeACE's flag, not the best: the best is taken over 336 to 1,344 definitions depending on
   the coefficient and is not comparable across them.
3. *Do models predict the flagged molecules worse than the rest.* `error_by_cliff_status`, running
   on arc now, output `/data/stat-ecr/scat9264/results/cliffs_f42`.
4. *Does knowing the flag make a cleanup work better.* `cliff_aware_cleanup`, running on arc now,
   same output directory. Her sentence behind it: "one of the ways I would like to assess it is if
   you train with and without cliffs during noise removal".

Two things found while running these, which are facts about the code and not decisions:

- `mmpdb` on the server crashed in its own fragmenter. RDKit used to write `_smilesAtomOutputOrder`
  with a trailing comma, `[0,1,2,]`, and now writes `[0,1,2]`. `get_atom_order_in_smiles` in
  `mmpdblib/fragment_algorithm.py` assumed the comma, dropped the last atom and tripped its own
  assertion on every molecule. Patched in place on the server at
  `/data/stat-ecr/scat9264/paper3_packages/mmpdblib/`. The local copy under
  `/Users/apunt/anaconda3/lib/python3.11/site-packages/mmpdblib/` has the same bug and is unpatched.
- `tests/experiments/framework/f42_cliff_coefficient_candidates.json` is matched by `*.json` in
  `.gitignore`, so it is untracked and `git pull` never carries it to the server. The server was
  running a stale copy with 23 settings null until it was copied up by hand on 2026-12-16.

One claim in circulation that the measured flags contradict: soergel does not equal tanimoto on 0/1
features. On the f42 flags the two overlap 44 per cent on `herg_ki` and 72 per cent on `caco2`.
braycurtis is the coefficient at 100 per cent against tanimoto.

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

**STATUS 2026-12-16: blocked on C5, in the other chat.** Her decision that this list follows the
cliff coefficient setting is recorded — "okay so this needs to be the same as list 2" — so there is
nothing to choose here independently. Once C5 is settled this is two lines of edits in `simeval.py`
and the reader in `hybrid_metric_scores.py`. **Do not write those edits yet and do not pick values
for the three tables.**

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
`KIRBY_NOISE_HYBRID_ROLES` (read at `tests/experiments/noise/similarity_space.py:149`) is for, and
it was empty, which is why all three were skipped. Whether they are ALSO model inputs is C7 below and is
still open.

**Check the names.** `binary_hybrid.HYBRID_REP_NAME` gives `hybrid_bits` and `hybrid_counts`.
`CLIFF_SETTINGS.json` listed `hybrid_bits__similarity`, a name nothing produces; corrected to
`hybrid_bits` on 2026-12-16 and `cliffs/_smoke_definitions.py` passes, 1,188 definitions. The noise
side still spells it `hybrid_bits__similarity`. Re-checked 2026-12-16, five files hold that
spelling: `noise/similarity_space.py` (lines 141 and 143), `noise/noise_helpers.py:2581`,
`papers/ledger.py:510`, `noise/_smoke_paper3_conditions.py:58` and `tests/test_papers_ledger.py`
(lines 1025 and 1241). All of them have to agree with the cliff side on one spelling.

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
   `src/noise_inject` and pulls on every setup. **Pushed 2026-12-16 as commit `a484e3c`**, "Grouped
   label flip for classification, and the version bump". An earlier version of this entry said it
   had not been pushed; re-checked, the branch is level with `origin/main`. The server gets
   `grouped_flip` on its next `. setup.sh`.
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

⛔ **E2 IS THE GATE IN FRONT OF THIS WHOLE FILE.** Her words, 2026-12-16: "it's blocking every single experiment right now". Every noise pass and every cliff pass searches in the per-dataset reduced space, and that space needs one number nobody has chosen. Build the experiment in `HANDOFF_BUILD_THE_REDUCED_SEARCH.md` first; the rest of this file waits on the cutoff she reads off its table.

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

### E2. MOVED to its own brief

The per-dataset reduced search, and the framework experiment that sets its cutoff, are now in
`HANDOFF_BUILD_THE_REDUCED_SEARCH.md` at the repository root.

It was moved out on 2026-12-16 because of her sentence that day: "it's blocking every single
experiment right now". Every noise pass and every cliff pass searches in that reduced space, so
none of them can start until the cutoff exists. It is the gate in front of this whole file, not
one item inside it.

**What this file still needs to say about it.** The noise and cliff searches do not run in the
full space, the fast space, or the pruned space. They run in a per-dataset reduced space whose
four axis lists come from that dataset's own finished search. Pass those lists explicitly to
`find_best_hybrid` -- it already takes `importance_methods=`, `allocation_methods=`,
`internal_evaluators=` and `rep_counts=` and only falls back to a constant when the caller passes
`None` (`find_best_hybrid.py:10539-10583`). Until the cutoff is chosen there are no lists to pass,
so do not write a default and do not fall back to `fast`.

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

---

## F. The outlines are being restructured while you work

`PAPER_3_OUTLINE.md` and `PAPER_2_OUTLINE.md` are being returned to the form they had before
2026-11-17, when commit `a929a144` deleted 30 handoff documents and folded their content into the
outlines. Paper 3's outline went from 3,793 words to 7,123, and its two companion documents --
`PAPER_OUTLINE_NOTES.md` for provenance and `PAPER_EXPERIMENT_TABLES.md` for the per-experiment
inventory -- were deleted with the rest. The brief is `HANDOFF_RESTORE_THE_OUTLINES.md`.

**What this means for the implementation.** Content moves between the outlines and those documents
without its meaning changing.

- **Cite the finding, never the line number.** A line reference into either outline written before
  the restructure is stale. If this implementation needs something an outline says, the sentence is
  copied into THIS file instead of pointed at.
- **The outline stays the source of truth for what runs.** Her standing rule, 2026-12-16: "many
  experiments were cut - if they're not mentioned in the outline DO NOT run them". The restructure
  does not change that list. If it appears to add or remove an experiment, report it as a fault.
- The decisions in sections A to E of this file do not move. They are recorded here, not in an
  outline.
