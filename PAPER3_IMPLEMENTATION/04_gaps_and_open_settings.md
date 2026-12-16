# 04. What is open, what is blocked, and by what

Written 2026-12-16 from her documents read in full that day: `PAPER_3_OUTLINE.md`,
`PAPER_3_NOISE_EXPERIMENTS.md`, `NOISE_GRID_CUT_WALKTHROUGH.md`,
`NOISE_GRID_MORE_DATA_NEEDED.md`, `AC_GRID_TEST_PLAN.md` Part 1 and Part 2.

Nothing here is a decision. Every open setting enters the code as a named input with no
default, and a run covers every value she listed.

---

## 1. Settings that are open, each with its candidate values

One block is one setting. Everything her decision file closed on 2026-12-15 and 2026-12-16 is NOT
here: the 456 count, the held-out cliff rule, the untuned support vector machine, the representations
(her "top two bases"), the definition scope, the three target shares, the search settings, how jobs
reach the queue, the crash check, the 30 datasets, and the three noise experiments deleted from the
ledger. Those are in `02_her_decisions.md` and in the brief as work, not as questions.

**The search count inside the noise experiments.** Her decision of 2026-12-16 is "yea I need pruned"
for `experiments_search`. What is still open is how many searches run inside the noise experiments
themselves: at 16 per configuration per fold, pruned is roughly 280 hours per dataset against fast's
29.

**The wall time the queue asks for.** Her words: "48 hours is not necessary either, you need to do
more research into long partition and queue times. Don't limit yourself here." Today the queue asks
only three shapes per cluster. The ceiling has to be read off the clusters, not off the user guide,
which gives the long partition a default of one day and publishes no maximum.

**Which portion of the noise grid the cutoff sweep runs on.** Decided in part, 2026-11-09: datasets
qm9, herg_ki, caco2, logd, herg; one fold ("Let's just do 1 fold", which fold she has not said); the
hybrid only ("Let's just look at hybrid"). Open: the noise conditions, the levels, and which cleaning
methods get the cutoff test.

**Her M and her L.** One detector and one label-handling method, chosen from the standard cleanup
run's own scores. Her words: "Look at the best outlier detection methods, call one M, and then
subsequent best label handling methods, call one L". The three pairs in `CLIFF_SETTINGS.json` are
testing only: "yes I like these but they are ONLY to be used for testing".

**Whether each of her three newly reachable hybrids is a space where neighbours are found, an input
of a configuration, or both.** The three are `hybrid_bits__similarity` and the two
`hybrid_counts__<model>`.

**`base_2` as a space where neighbours are found.** The cut of the second base representation stands
for the inputs; whether it covers the spaces is open. `noise_helpers.CONFIGURATION_SPACES` and
`similarity_space.GROUP_SPACES` both still hold it.

**Repetitions and folds for the hybrid comparison across the metrics.** Both are required arguments
with no default, marked "not decided" in the code itself. Everything else in that comparison is
decided.

**The option imbalance in the nearest-training-molecule comparison.** Her words of 2026-11-02 leave
two options: give the two sides the same number of options, or choose each fold's setting on that
fold's training molecules. The imbalance is larger than the outline says — 216 hybrid cells against
36 baseline cells at 18 settings, because the hybrid pool is both weighting conditions and the
baseline pool is the unweighted one only.

**The exponent applied to the importance weights, and whether they are rescaled.** Both named open
in the code, both stamped into the result: 0.5 when unset, and the 'mean1' convention.

**Whether `herg_ic50` needs a representation list.** `DATASET_REPS` has no entry for it. The outline
asks for its repeat-measurement results, which the noise experiments produce by building its
replicate groups themselves.

**Which two of the four cliff pieces of work the outline's "two cliff experiments" are.** The ledger
plans four per molecular dataset and the outline names none of them by name.

---

## 2. Work that cannot produce a number until something outside the repo arrives, or until a route is built

**No hybrid has ever built on a MoleculeACE target.** `decided_grid.json` has no `moleculeace_*` row,
so every per-fold search on one of their targets is refused, caught and recorded. All 30 targets'
stored results carry the hybrids refused for both input kinds. The 2026-12-04 reading that her three
target shares were chosen from therefore held no hybrid at all. `AC_GRID_TEST_PLAN.md`'s correction
of 2026-12-01, which says that script builds its own hybrid per target at run time, is wrong about
the outcome: it tries and is refused.

**`matched_molecular_pairs` on anything but the three ChEMBL targets.** It reads a pair list the
loader ships, and only the three Dablander targets ship one. Her instruction of 2026-12-15 is to
install mmpdb and build the lists, which makes it a cliff definition on every small-molecule dataset.
mmpdb was checked on 2026-11-28 and is installed on neither the laptop nor the server.

**The 15 MoleculeACE representation files that do not exist**, about 25 minutes of work. A per-fold
run on their targets raises without them.

**The three published cliff models' flag files.** None exists and each is recorded as absent with its
reason. Her decision of 2026-12-15 drops all six such models as comparison points, because every one
predicts potency and is graded against MoleculeACE's own flag, so none produces a cliff flag to
compare against. The published comparison points become Dablander et al. 2023 and Cuccarese 2026.

**`herg_ic50` has no per-dataset representation list**, so no hybrid builds for it as the code stands.

## 3. The disagreements in today's code, from her own documents

Each one is two things that disagree. The implementing chat fixes the code, not the document.

**n45 lists `outlier_only_p05`; the run plan gives `outlier_only_p05` no place in the ledger.**
`predicted_auroc_wider`, recorded by n45, predicts from the size of the injected noise alone
how well a detector should score. It assumes the molecules outside the damaged share kept
their labels. That is true under `outlier_only_p05` and under no other condition. Her
instruction, 2026-12-15: "okay then test it only with that condition, whats the problem?"

**Her five TBD2 hybrids against what the noise experiments can reach.** Three of her five
(`hybrid_bits__similarity` and the two `hybrid_counts__<model>`) are not reachable from
`tests/experiments/noise/`. Reaching them needs `similarity_space.HYBRID_SPACES` and the
recipe source in `n07.fold_similarity_spaces` changed together.

**The three searches against what the noise experiments set.** `pruned`, `fast` and `full` are
set per piece of ledger work from `RUN_SETTINGS.json` through `KIRBY_SEARCH_SPACE` and
`KIRBY_SEARCH_PRUNING`. Inside the noise experiments neither variable is set, so
`search_space_mode()` returns `'decided'`. Her words on that fallback: "well this was a quick
patch for the thesis NOT the papers".

**`PAPER_3_OUTLINE.md` says "the eight hybrids" in one place and twelve in another.** Her TBD2
list has eight entries, three of which are not hybrids (two base representations and ECFP4),
and the comparison scored twelve candidates, because a search given a restricted input splits
four ways. The script's own header says the number is not fixed at eight.

**Goal 2 of the similarity-evaluation tables has no row to rest on.** `candidate_hybrids` in
`hybrid_metric_scores.py` builds hybrids only, so no single representation is scored and the
table cannot yet say a hybrid beats a base feature set. Her TBD2 line already names the single
representations that belong in it: the top base plus ecfp4, or the next best if the top is
ecfp4.

**The ledger plans four pieces of activity cliff work per molecular dataset; the outline names
none of them and refers to "the two cliff experiments".** Recorded, not asked.

**s09 has never run and no folder exists.** It fits nothing and assembles the per-fold
hybrid-minus-representation tables from s02, s04, s05, s06 and s08. Two changes the outline
names: s04 and s06 are not in this paper, so those inputs become optional rather than
required; and it pairs each hybrid with the single representation its input chose, so s02's
change of that choice has to land before s09 reads it.

**`cliff_sets.py` crashes when given `--folds` alone.** Its `main` passes an empty config, so
the fold count is missing and it raises `KeyError: 'n_splits'`. Setting
`KIRBY_NOISE_N_FOLDS=5` with `--folds 0` runs her five-fold split and takes fold 0 of it.
Found 2026-12-16 by running it.

**Any n43 to n47 result or checkpoint written before 2026-12-01 does not resume.** The input
list changed that day, so the fingerprint differs.

---

## 4. What the coefficient lists are, and which are settled

Four lists of coefficients exist in the code and they do not match.

**List 1, finding a molecule's nearest neighbours.** manhattan, cosine, minkowski p=0.5; only
the first two above 5,000 molecules. Settled by her on 2026-10-05 and recorded in
`tests/experiments/framework/KNN_SEARCH_SPACE_RECORD.md`, on f18, f34_cross, f34_full_sweep,
f38, neighbour-overlap counts and timings. `similarity_space._CDIST` refuses any other name on
a feature space. Tanimoto enters only through the fixed ECFP4 space `tanimoto_ecfp4`. Her
word: "List 1 - confirmed good".

**List 2, the cliff definition's coefficients**, five in `CLIFF_SETTINGS.json`. Three come
from list 1; Tanimoto and Dice come from the activity-cliff literature. No candidate table
exists. Her words, 2026-12-15: "stop writing stuff, nothing has been decided except list 1".
What she asked for in order to make this list: the four cliff scripts used to produce it, and
the comparison she named — "I recall defining a cliff in MANY ways / and one of the ways I
would like to assess it is if you train with and without cliffs during noise removal".

**List 3, the similarity experiments' coefficients**, six in `distance_config.DISTANCE_METRICS`:
the four of list 1's family plus two overlap forms she approved 2026-11-02. Her decision,
2026-12-15: "euclidean should stay in list 3".

**List 4, the hybrid comparison's coefficients**, taken from `simeval` per feature kind:
`BIT_COEFFS` tanimoto, dice, cosine, tversky, euclidean; `COUNT_COEFFS` tanimoto, dice,
cosine, soergel, euclidean; `CONT_COEFFS` cosine, euclidean. No decision of hers covers this
list. Her sentences, 2026-12-15: "shouldn't this be the same as list 2" and "okay so this
needs to be the same as list 2".

**Why one coefficient produces three times the definitions of another.** In
`COEFFICIENT_ROUTES` a plain distance routes as unbounded; overlap scores and cosine route as
bounded. A bounded coefficient gets fixed cutoffs and shares of pairs, an unbounded one gets
shares only.

**The breadth problem, measured 2026-12-16.** A framework run over 13 candidate coefficients on
hERG Ki fold 0 produced 7,980 cliff definitions (cosine 1,344; tanimoto 1,344; dice 840;
tversky 504; eight plain distances 448 each; soergel 336). The cleanup stage fits a model per
definition times detection method times label-handling method times downstream model times
feature space, which does not run at that breadth locally or on the server. Narrowing it — one
representation and one gap rule held fixed so only the coefficient varies — is hers.

**Coefficient cost, measured locally 2026-12-16.** At 1,412 molecules by 2,048 binary features
tanimoto, dice, cosine, tversky and euclidean each take about 0.1 s and soergel 72.7 s. At
5,028 molecules they take about 1 s and soergel 1,134.9 s. The distances are not the cost; the
model refits are.

---

## 5. What only she can do

- Keep all three search steps open in `RUN_SETTINGS.json`.
- `ledger.py extend --all`. Never `replan`: it rewrites `RUN_SETTINGS.json`.
- Name M and L at the checkpoint, after the four similarity-comparison datasets finish and
  before the variant cleanups run.
- Narrow the cliff definitions per coefficient before the second stage of the coefficient
  comparison can run.
- Decide whether the three published cliff models' per-molecule predictions are obtained.
