# How every item in the noise grid is judged, shown on one item

DRAFT 2026-12-09. The text agreed with Adelaide (2026-12-04 to 2026-12-09) is kept word for word.
Every line written by Claude after that starts with "Proposed change, not agreed:" or sits under a
heading that says so. Everything is for Paper 3.

Agreed with Adelaide 2026-12-04 to 2026-12-09. The example item is `local_variance_ratio`, a
neighbor detector (`src/kirby/utils/noise_estimation.py`, `LocalVarianceRatioEstimator`). For
regression it scores each molecule by how far its label sits from its neighbors' mean label,
divided by the spread of the neighbors' labels. A high score means the molecule differs from its
neighbors more than they differ from each other. The flagged molecules go to a cleanup.

Every item on the list of things that could be cut is judged the same way: the axes below are
written for that item, and every question under every axis is answered with its results.

## What the results are (agreed 2026-12-09)

Her words, 2026-12-09, on judging each item on the old experiment that tested the same thing:
"yes i like that, but if there's no exact match, look for a nearby one, use your "brain"".

- No results exist from today's Paper 3 code (n43 to n47) on a real dataset. The one exception is
  a herg_ki file of 11 results, written 2026-10-31, before n44 was finished.
- Every result on a real dataset comes from the older experiments (n01 to n42, c10), in one server
  run, `run_2026_10_06`. The newest copy is `/Volumes/seagate/kirby_results_2026-10-10b`. That run
  is the one set of experiments.
- Each item is matched to an old experiment in one of three ways:
  - **exact:** the old experiment ran the same method with the same setting;
  - **nearby:** the closest old experiment differs, and each difference is listed;
  - **none:** no old experiment ran anything close.
- Her decisions of 2026-12-09 on "nearby" matches, by kind of difference:
  - The method's code was fixed after the old run: "no, not close enough". The item has no old
    result.
  - The old run used different model inputs or models: "different models is fine".
  - Every other kind (the old run only graded the detector; used only some cleanups; picked its own
    neighbor space; measured something close but not the same) is decided case by case by the
    item's workflow. Her words: "use what you can? But obviously its missing data so that may
    affect the results on a case-by-case basis. The whole reason I want a workflow is so agents
    can handle these cases and report back to me with intelligent, well-researched answers". On
    grading only: "If you're looking to see how well it removed noisy labels, that's
    insufficient".
  - The old run searched the representations on clean labels, Paper 3 on damaged labels: "kind 4
    is close enough" (2026-12-09).
- Every item that lacks data goes on `NOISE_GRID_MORE_DATA_NEEDED.md`, kept up to date by every
  step. Her words: "I also need a running list of what I need more data on". Her words on when
  those items are decided: "There's a certain checkpoint in the noise experiments - after a
  certain amount are run a bunch gets cut. Some of this cutting may happen there if I am missing
  the data".
- Proposed change, not agreed: so the cutting happens at two points, not one.
  - Now, on old results: every item with enough old data is judged and kept or cut.
  - At the checkpoint: the items on `NOISE_GRID_MORE_DATA_NEEDED.md` are judged on today's code,
    once their results exist. Their pages are written then, by the same steps.
- Proposed change, not agreed: the checkpoint is not in the run's code. The Paper 3 ledger
  (`tests/experiments/papers/plan.py`, `unit_deps`) gives no noise unit anything to wait for. On
  each dataset the units are claimed in the order n43, n44, n45, n46, n47, n15, n20, n36, and
  several jobs can run them at once. The n44 variant cleanup run is not a ledger unit at all: it
  runs only when `KIRBY_N44_SECOND_RUN` is set by hand. So n43 starts before n44 on every
  dataset, and n45 to n47 run alongside n44 or after it, with nothing holding them. The only hold
  in the code that waits on her choice is on the cliff units, until her M and L are written in
  `CLIFF_SETTINGS.json`.
- Proposed change, not agreed: an item with several old experiments is judged on one of them, the
  one with the fewest differences from today's code. Ties go to the one with the most datasets.
  The others are listed, not pooled.
- Proposed change, not agreed: every score pair of a "nearby" item carries its list of differences
  beside it, so a result from different code is never read as today's code.

## What the new chat produces

- A workflow reads every result, axis by axis, using only the words defined below. No new
  statistics.
- For every item it reports the score pairs under every axis, and writes a recommendation.
- The chat must spend the tokens. Every result is read in full, for every item. Nothing is
  summarised away, sampled or skipped.
- Adelaide then steps through the items one at a time with Claude and decides what to keep.
  Nothing is cut automatically. Her words: "this will be collaborative, and theere is a limit to
  the amount of automated work you will do".

## Words used under every axis

- **Score pair:** the untreated top score and the score with this item applied, in the dataset's
  own metric.
- **Works:** the score pair goes up (her "worked": raised the top score), and it ranks near the
  top of the items it is compared with, on the same labels, model and model input. Her words: "by
  meaningful I mean top 3-5 results".
  - The bar depends on how many items are compared (her words, 2026-12-14: "3-5 was a random
    example ... If I'm looking at 20 detector methods, maybe look for top 3-5. But if I'm looking
    at 3 values for k, I'm probably looking to keep 1 or 2 only. Or all 3 if the results are
    spread. It's called nuance").
  - Many items (such as 20 detectors): a top 3–5 result somewhere.
  - A few values of one setting (such as k 5, 10, 20): keep the 1 or 2 best; keep all of them if
    which value is best changes from dataset to dataset.
  - Scripts only collect each item's numbers. Keep or cut is decided by reading that item's
    numbers, never by a fixed rule in a script.
  - Open: whether a gain smaller than refit noise counts. Refitting the same model with a new seed
    moves the score by a median of 2.66% for the DNN and 1.61% for LightGBM. Measured, not signed
    off.
- **Mediocre:** the score pair goes up, but the item never reaches the top 3–5.
- **Worse than doing nothing:** the score with the item is below the untreated score.
- **Consistently:** true on every value of the other axes in that slice. Flexible: whether "most"
  is enough.
- **Similar:** two sets of score pairs printed side by side and read. Flexible: how close counts
  as similar.

Proposed change, not agreed, on "works": the rank needs every item's score pair on the same labels,
model and model input. Items from two old experiments are on the same labels only if their noise
draws match. Whether the draws match across n07, n23, n24, n25, n31 and n42: not checked. n42 ran
the n02, n07, n23, n30, n31, n32, n33, n35 and n41 families on one set of labels, so n42 is where
most ranks can be computed. Where no shared labels exist, the page
says "no rank" and the item cannot be called "works" or "mediocre", only "goes up" or "worse than
doing nothing".

## The axes for `local_variance_ratio`, with their questions

**Dataset**
- Results: every score pair on each dataset, every other axis kept separate, with each pair's
  rank.
- Does it work only on some datasets?
  - Criterion: it works on that dataset.
- Is it consistently mediocre on a dataset?
  - Criterion: mediocre on that dataset.
- Is it consistently worse than doing nothing on a dataset?
  - Criterion: worse than doing nothing on that dataset.
- Does it work on small molecules but not antibodies, or the reverse?
  - Criterion: the answers above, read across the two groups of datasets.

**Noise condition**
- Results: every score pair for each condition. The two outlier conditions are kept apart.
- Does it work only under some noise conditions?
  - Criterion: it works under that condition.
- Is it consistently mediocre under a noise condition?
  - Criterion: mediocre under that condition.
- Is it consistently worse than doing nothing under a noise condition?
  - Criterion: worse than doing nothing under that condition.
- Does it fail where whole scaffold families are shifted together, since its neighbors are shifted
  with it?
  - Criterion: the score pairs under that condition, beside those under the others. Which
    condition name in the code does this: not checked.

**Noise level**
- Results: every score pair at each level, including level 0, where no noise is added.
- Does it work only at some levels?
  - Criterion: it works at that level.
- Is it worse than doing nothing when no noise is added?
  - Criterion: worse than doing nothing at level 0.

**The cleanup it feeds**
- Results: every score pair for each detector and cleanup pairing.
- Does it work only with some cleanups?
  - Criterion: it works with that cleanup.
- Is it consistently mediocre or harmful with a cleanup?
  - Criterion: mediocre, or worse than doing nothing, with that cleanup.

**That cleanup's setting (share flagged, or strength)**
- Results: every score pair at each share or strength.
- Does it work only at some shares or strengths?
  - Criterion: it works at that value.
- Do two shares or strengths give similar results?
  - Criterion: similar.

**Its own settings (neighbor count 5, 10, 20; weighting)**
- Results: every score pair for each setting.
- Does it work only at some neighbor counts or weightings?
  - Criterion: it works at that setting.
- Do two of its settings give similar results?
  - Criterion: similar.

**Neighbor setting (space, distance)**
- Results: every score pair for each space and distance.
- Does it work only in some spaces, or with some distances?
  - Criterion: it works there.
- Is it harmful in a space or with a distance?
  - Criterion: worse than doing nothing there.
- Do two neighbor settings give similar results?
  - Criterion: similar.

**Model**
- Results: every score pair, stored for each model.
- Does it work only with some models, and when it works, does it work well?
  - Criterion: it works with that model; the size of the gain is read from the score pairs.
- Is it harmful with a model?
  - Criterion: worse than doing nothing with that model.

**Model input**
- Results: every score pair, stored for each model input.
- Does it work only on some model inputs?
  - Criterion: it works on that input.
- Is it harmful on a model input?
  - Criterion: worse than doing nothing on that input.

**Across all the axes**
- Is it consistently mediocre everywhere?
  - Criterion: mediocre on every slice.
- Does it give similar results to any other item on the full list (detectors, cleanups, flagging
  methods, training methods, structure-specific fixes), everywhere or on some values? Her words:
  "I want to idnetify things that have high agreement".
  - Results: its score pairs beside each other item's score pairs on the same labels.
  - Criterion: similar.
- Where it works, does it beat random flags sent through the same cleanup?
  - Results: the score pair for random flags at the same share. Whether the one set of experiments
    holds random flags at every share: not checked.
- Does a pattern appear only in a combination of two axes, such as one model under one noise
  condition?
  - Criterion: read from the score pairs and reported. No new statistic.

How the axes and questions are written for any other item: the axes are chosen for that item
("every single item will need its own criteria"), one list of questions per axis, each question
asked once, plain lists, no tables.

Proposed change, not agreed: every axis also states what the old results cannot answer for that
item, as its own line. For example, for `local_variance_ratio` the old n11 results have:
- 7 datasets, of which 3 are not Paper 3 datasets;
- fold 0 only;
- levels 0, 0.05, 0.1 and 1.0, not Paper 3's 0, 0.5, 1.0 and 1.5;
- no hetero_seen condition.
So the noise level axis has one Paper 3 level with no noise added (0) and one with noise (1.0), and
the Paper 3 levels 0.5 and 1.5 are "no results".

## Proposed change, not agreed: what each item's page carries beyond its axes

Each item gets one page, in this order:
1. The item, its kind, and the Paper 3 file it runs in.
2. Its match: exact, nearby or none; the old experiment and setting; the differences, counted.
3. What the old results cover: datasets (which are Paper 3 datasets), folds, conditions, levels,
   models, model inputs. Paper 3 datasets with no old result are listed by name.
4. Old code against today's code: each change to the item's code after `run_2026_10_06`, with its
   date.
5. Thesis against Paper 3: which thesis table or figure used the item, and every
   `PAPER_3_OUTLINE.md` sentence that needs the item, quoted.
6. Run cost in Paper 3: fits per dataset, by dataset group. Fit time: not measured for any item,
   because no old result records elapsed time.
7. The axes and their answers, as above.
8. The recommendation, in one paragraph.

Reason for items 5 and 6: her words, "make sure I'm not cutting the things I need to test" and "at
its current capacity my experiments will never finish".

## Proposed change, not agreed: the steps, each one a workflow

Nothing in a step is run until she approves that step.

**Step 1. Reading (done 2026-12-09).** Agents read the code and results in full and returned
reports. They are on Seagate in `/Volumes/seagate/noise_grid_process_2026-12-09/reports/`:
- `code_n44.md`, `code_n47.md`: today's code for n44 and n47;
- `git_timeline.md`: every dated change to the noise code;
- `results_inventory.md`: every result file that exists;
- `thesis_vs_paper3.md`: what the thesis reports against what Paper 3 runs, and the outline
  sentences that depend on a noise item;
- `old_results_n44.md`: each n44 item and setting matched to old results (166 rows);
- `old_results_n43_n45_n46_n47_other.md`: the same for n43, n45, n46, n47, n15, n20, n36, the
  model inputs, and the noise conditions and levels (165 rows).

**Step 2. She approves the matches.** She reads the two `old_results_*` files. Any "nearby" match
she rejects becomes "none". The 6 rows marked "not checked" are checked first.

**Step 3. One script reads the results once.** The script reads every old row that a matched item
uses and writes every score pair, per item, per axis value, with its rank among items on the same
labels, model and model input. She approves the script before it runs. Ranks are computed once for
all items, so no item is judged before every other item's score pairs exist.

**Step 4. One workflow per item.** An agent writes the item's axes and answers every question from
the step 3 tables. A separate agent then does the check below, and re-opens the result rows to
confirm each score pair quoted, not only the page's form.

**Step 5. She steps through the items.** Proposed order: by kind, and within a kind by fits per
dataset, largest first, so the cuts that save the most run time come up first. Items with no old
result come last, as one list (below).

## Proposed change, not agreed: items with no old result

These 40 items have no old result, exact or nearby. Each needs today's code to run before it can be
judged, or a decision without results. Fits are per dataset, from `paper3_counts.csv` and
`count_paper3.py` (4 December) and, for n43, `count_n43_n45.py` (4 November), all in
`scratchpad/paper3_grid_counts/`. Fit time is not measured for any of them.

The n44 fit counts below are for the 17 regression datasets of 5,000 molecules or fewer where both
models take a sample weight. The full per-group counts are in `old_results_n44.md`.

n44 detectors (10): leave_one_out, feature_outlier, neighbor_label_spread, net_small_loss,
net_josrc_test, net_loss_mixture, net_meta_weight, net_trusted_weight, net_evidential_spread,
label_zscore. Each costs 110,740 or 112,700 fits per dataset.

n44 cleanups (4): network_rewrite and ema_rewrite (268,170 fits each per dataset), score_weight
(38,850), invvar_weight (1,470; its 596 old rows all have no score).

n44 cleanup settings (3): reliability_weight strengths 0.3, 1 and 9 (4,410 fits each).

n44 pairing rule (1): score_weight paired only with a flag detector or one of `UNIT_DETECTORS`.

n43 (14):
- mentornet_dd;
- xgboost pseudo-Huber at c 0.5, 1.0, 1.5 and 2.0, and xgboost absolute loss;
- gp_ml_nugget, gp_nugget_cv, gp_nugget_from_gamma, gp_nugget_cp, lightgbm_plus_gp_residual, the
  lightgbm host, gp_means_ml_nugget, gp_means_per_molecule_alpha.

n45 (1): part (b), grading against database disagreement.

n46 (6): real censoring on adme_hlm and adme_rlm; the three n26 fits of error against repeat
count; within_document_rank.

n47 (1): propagation of injected noise under gaussian.

## Proposed change, not agreed: what the reading found (2026-12-09)

These are facts from the reports, not verdicts. Each needs her decision.

**Counts of items and settings.**

One row is one kind of item. The numbers are items and settings.

| Kind | Exact | Nearby | None | Not checked |
|---|---|---|---|---|
| n44 detectors | 3 | 23 | 10 | 0 |
| n44 flagging settings | 6 | 18 | 0 | 0 |
| n44 cleanups | 11 | 12 | 4 | 0 |
| n44 cleanup settings | 28 | 12 | 3 | 0 |
| n44 pairing rules | 3 | 6 | 1 | 0 |
| neighbor settings | 23 | 3 | 0 | 0 |
| n43 training methods and settings | 11 | 22 | 14 | 0 |
| n45 grading parts and settings | 7 | 2 | 1 | 1 |
| n46 structure-specific fixes and settings | 23 | 24 | 6 | 1 |
| n47 measurements | 13 | 4 | 1 | 4 |
| n15, n20, n36 | 2 | 1 | 0 | 0 |
| model inputs | 3 | 1 | 0 | 0 |
| noise conditions at each level | 20 | 4 | 0 | 0 |

**How far the old results reach.**
- Nearly every old result is fold 0 of 5. Paper 3 runs 5 folds.
- 15 of the 28 Paper 3 datasets have no thesis noise result. They include qm9_mu, qm9_alpha,
  adme_hlm, adme_rlm and the ChEMBL datasets. At least one of the 15, ginkgo_hic, has an old c10
  result. How many of the 15 have any old result: not checked.
- Levels 0.5 and 1.5 ran on 2 old datasets in n07, n23 and n42. They ran on more in n31 (8
  datasets), n34 (5), n39 (8) and n40 (6). Censoring 0.1 and 0.4 ran on 2 old datasets.
- hetero_seen never ran. The nearest old condition is n38's dense_oofmse on 4 datasets.
- The old run also has base_2 and the cut conditions sparse_dprime_up_p10 and dense_oofmse. These
  rows are left out of the judging.

**Old code differs from today's for these methods.** Fixed after the run: confident learning
(now cleanlab), self-paced learning, DivideMix, MentorNet, the heteroscedastic GP (now Kersting
2007), prox_smooth (forest proximity), and the tanimoto neighbor setting (unparseable SMILES
skipped). Their old results are "nearby", never "exact".

**Old rows with no score.**
- gp_smooth: every n42 row, and 1,722 of 2,253 n07 rows. Scores exist on 4 antibody datasets only.
- invvar_weight: all 596 n42 rows.
- constant_lift: 1,934 of 2,252 n07 rows, and 333 of 380 n42 rows. The n25 rows all have
  scores. Whether the n30 rows have scores: not checked.

**The neighbor detectors never read the weighting.** n44 passes the neighbor lists to the neighbor
detectors without the weighting (around line 1001). So the neighbor detector scores are the same
under rank and under inverse_square. The scores are cached, so they are not computed twice. The
cleanups that read neighbors do get the weighting, so their fits differ between the two. n42's
docstring records the same behavior as deliberate (lines 76-77). Old n07 and n25 pass the
weighting to the detector; whether the old run's n07 and n25 rows carry that: not checked. So
weighting is an axis for the cleanups and not for the neighbor detectors, in today's code.

**Run cost.** The neighbor part of n44 costs 1,728,720 fits per dataset on the 17 regression
datasets of 5,000 molecules or fewer where both models take a sample weight, and 1,605,240 on the
other 3 regression datasets of that size. Both are for the 3 kept neighbor settings. Each kept setting is about
a third of that. `PAPER_3_NOISE_EXPERIMENTS.md` section 17 gives 124,915,705 n44 results over all
28 datasets (dated claim, not re-counted).

**Things in today's Paper 3 code that disagree with each other.**
- n15 and n36 still run base_2. That is consistent: base_2 was cut from n43 to n47 only, and n15,
  n20 and n36 "keep the screen, their grids being open" (`plan.py` lines 122-123). Listed so it is
  seen.
- The run plan gives n36 a unit on all 28 datasets. n36 skips every dataset except herg_ic50 and
  bindingdb_kd, and bindingdb_kd is not a Paper 3 dataset.
- n45 lists outlier_only_p05. The run plan gives outlier_only_p05 no unit.
- within_document_rank runs only with an xgboost model. herg_ic50 has none, so it never runs.
- `PAPER_3_OUTLINE.md` says "the twelve methods for learning with noisy labels". n43 has 9.
- `PAPER_3_OUTLINE.md` says "Five methods were tried under clipping and nothing else". n46 runs 11
  censoring methods, controls and model swaps, with 3 seeds of the shuffled control.

**Outline sentences an item cut could break.** The full list, quoted, is in
`thesis_vs_paper3.md` part 4. Examples:
- "Flag sets built from the injected noise at a set accuracy (none right, a quarter, half, three
  quarters, all), each cleanup applied" needs n45 part (e) and the oracle flag settings.
- "Shuffled detector scores show whether the choice of molecules mattered" needs the shuffled
  controls.
- "the nearest-neighbor Shapley value is the one detector above chance under clipping on every
  dataset tested, and was never used to clean" needs knn_shapley. This sentence is in a TODO
  comment in the outline, not its body text.

## Agreed 2026-12-14: the pause in the ledger, and re-assessing there

- The noise grid (n43 to n47) runs fold 0 only. Folds 1 to 4 are the ledger step
  `paper3_noise_rest`, at the back of the queue: they start only when no other unit can. No gate
  (her words: "you don't need a formal pause, just after fold 0 the queue gets shifted").
  `tests/slurm_scripts/runbook/PAPERS.md`.
- When to stop and judge: about 60% of fold-0 results in (her words: "maybe when 60% of the
  results are in for fold 0 we make the decisions"), and fold 0 in on the four datasets of the
  similarity comparison (agreed 2026-12-14: "sure I like this").
- At the pause, in order:
  1. A short script collects each item's fold-0 score pairs from the run's `noise/` folder.
  2. Claude reads each item's numbers and writes keep or cut, with two sentences of evidence.
  3. She decides.
  4. The cuts go into the grid code.
  5. Folds 1 to 4 run on what is left, from the back of the queue.
- No checker agents on wording. Her words: "Make sure this NEVER happens again. this is a waste of
  tokens". Agents, if any, judge items; wording is fixed by Claude in the reply.

## Reference: her tests for a cut

"Consistently poor or mediocre results" and "Results that are heavily in agreement with another
method/setting - no use running the same thing twice". On "poor": "it has to show CONSISTENTLY
poor performance. It may even be easier to think of it as an inclusion criteria. Does it produce
any meaningfull results across any of the axes? And by meaningful I mean top 3-5 results".

## Reference: her pooling rules

- Never pooled: each noise condition (the two outlier conditions are two), each dataset, each
  noise level, each setting of a method, each detector and cleanup pairing, each neighbor setting.
- One set of experiments, never several compared: "just fucking choose one set of experiments,
  don't try to compare a bunch of outdated ones".
- Averaged: repetitions of the noise within the same experimental setup, and folds from the same
  experiment.
- Models and model inputs: "pooling is semi-appropriate but I should be able to ask you about
  model-specific performance and you should know off the top of your head". Every result is
  stored per model and per model input.

## Reference: the check after every item

Her words: "after every single "decision" is made, you'll need to do another check to make sure
it's been through this process, cross-referencing it with this walkthrough". After each item's
recommendation, a separate check opens this file and confirms for that item:
- its axes were written for it;
- every question under every axis was answered, with its score pairs;
- nothing was pooled against her pooling rules;
- only the words defined above were used, and no new statistic.

Proposed change, not agreed: the check also re-opens the result rows the page quotes and confirms
every score pair matches them, and confirms every "nearby" score pair carries its differences.

An item that fails the check is done again. No item is reported done without passing it.
