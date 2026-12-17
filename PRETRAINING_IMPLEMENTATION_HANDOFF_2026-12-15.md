# Pretraining on a hybrid input — implementation handoff

Written 2026-12-15 for the chat that implements this. Everything here was decided by Adelaide
on 2026-12-14 and 2026-12-15, with her sentence quoted beside each decision. Nothing in this
document is open unless it says so.

The evidence behind each decision is in `PRETRAINING_ON_HYBRID_INPUT_2026-12-09.md`, section 9
and open items 1 to 19. Read that file before changing anything here. Do not write into
`PRETRAINING_PLAN_2026-11-27.md`.

---

## 1. What is being tested

Whether a model pretrained on a hybrid of fingerprints and descriptors beats published models
pretrained on SMILES or graphs.

Her sentence, 2026-12-09: *"I have a suspecion this will beat out other pretrained models"*.

This is not a search for a better hybrid. The hybrid is fixed before pretraining starts and
never changes again. Her own constraint: *"I'd need to settle on a 'best recipe' and stick
with that throughout pretraining and beyond"*.

The comparison is internal. Her network and the published models' released checkpoints are all
scored on her eleven datasets with her scaffold folds. Her sentence, 2026-12-15: *"the whole
point of the parallels was that it had identical training to the existing pretrained models so
I could accurately compare industry standards"*.

---

## 2. The hard rules

**The molecules the network pretrains on are never the molecules of her eleven datasets.**
`human_microsomes` is `adme_hlm` and `microsome_all` is `adme_hlm` plus `adme_rlm`, and both
are datasets this experiment predicts on. Pretraining on either trains on the test molecules.
A run that does this produces nothing usable and the error is only visible days later.

**No patient data.** TCGA, ANNITIA and NHANES never appear, in any form, in any count, figure,
table or handoff. Do not open their files.

**Every term comes from `VOCABULARY.md`.** Read it before writing any comment, document or
reply. "Blueprint", never "recipe". "Features", never "columns". "Molecules", "samples" or
"folds", never "rows".

**No setting is decided unless she wrote the value.** Published, conventional, already in the
code and "a document says so" are not decisions. If something is missing, write the code with
that setting as a named input with no default and say which setting it waits on.

**The ChemBERTa parallel is flawed and every write-up has to say so.** See section 6.

---

## 3. The decisions

### What pretrains on what

One row is one parallel; the column is molecules.

| parallel | what the network predicts | molecules |
|---|---|---|
| GraphMVP | a 3D feature block against a 2D feature block | 50,000, five conformers each |
| SELFormer and MoLFormer | the hidden features themselves | 2,084,472 |
| her own | a measured ChEMBL activity | 2,084,472 |
| GROVER | which of 85 RDKit functional groups are present | 11,000,000 |
| ChemBERTa | 200 RDKit descriptors | 11,000,000 |

Her words: *"this looks good"*, and *"I'm okay with that cut"* on the ChemBERTa row.

The 2,084,472 is ChEMBL v30, which is exactly SELFormer's published protocol. The 11,000,000
needs a ZINC15 download on top of ChEMBL; GROVER and ChemBERTa share it.

### The representations in the search

Out: **mordred**, **graph_kernel**, **dimenetpp**. Everything else in the list stays.

- mordred, by her decision of 2026-12-15: *"yes let's do the search without mordred, that will
  have to be added to the experiments ledger"*. It is 2,547 ms per molecule, 88 of the 108
  hours per million molecules on 8 cores.
- graph_kernel, because its width depends on which molecules it sees — 546 features on 200
  molecules, measured 2026-12-14 — so a blueprint built on it has no fixed width.
- dimenetpp, by her decision on open item 12: no way to load published weights exists for it,
  and its output is near-constant at about -0.01 R².

### The model

Networks only. Her words: *"don't include the non-weighted models"*. CatBoost and GP do not
appear, because neither has weights to carry. The DNN is pretrained, and the same DNN trained
from scratch on her dataset is the floor it is compared against. A tabular transformer
(FT-Transformer, TabNet, VIME) is the other candidate she accepted; a CNN or a sequence model
is not, because the hybrid's features have no ordering.

### How features carry from the search to the pretraining molecules

The stored choice. Her words: *"yes a stored choice is the correct way to do it"*. The
blueprint's stored representation-and-index pairs are applied to the pretraining molecules
through `apply_feature_selection` in `src/kirby/hybrid.py`. This is the same step every fold
of every search already runs on its validation molecules. It raises rather than returning a
narrower matrix when a representation is missing or an index is out of range.

### How a hidden feature looks to the network

Her version, decided 2026-12-09 and reaffirmed 2026-12-15 with *"my version"*. A hidden
feature's slot holds 0, plus a second 0/1 input per feature saying whether that feature was
hidden. Input width is twice the budget in features. MoLFormer's split — a tenth left
untouched, a tenth given a random value — is **not** used.

### The fraction of features hidden

Run three values: **0.15, 0.30 and 0.60**. The fraction changes only the pretraining, not the
feature build, and the build is shared, so each extra value costs one network's training —
3.6 hours at 200 epochs, 119 hours for three values across eleven datasets.

Where each comes from: 0.15 is MoLFormer's, SELFormer's and ChemBERTa's, all masking SMILES
tokens; 0.30 is VIME's released default and a 2026 tabular comparison study's; 0.60 is SCARF's.
SubTab uses 0.20 and TabNet 0.80.

### The GraphMVP parallel

Two searches, not a projection. Her words: *"can't I run a hybrid search where it selects a set
number of 3d features (inputting only 3d reps/views/augmented features) and then a 2d search
and use those together?"*.

A 3D-only search and a 2D-only search, each with the same budget, give two groups of equal
size by construction. The published work projects both to a shared width of 300 only because
its two groups differ in size; that projection is not needed here.

The 3D-only search draws from `coulomb_matrix`, `usr`, `usrcat`, `pharmacophore3d`, `e3fp`,
`tda`, `schnet`, `unimol`, `unimol_v2`. The 2D-only search draws from the rest.

### schnet

Run with its published QM9 weights, by passing a QM9 target index of 0 to 11 to
`create_schnet`. Her word: *"sure"*. As registered today it passes nothing and gives the
activations of a randomly initialised network.

### Dropped

- **ChemBERT** as a parallel. Her word: *"drop it"*. Its checkpoint ships with no training
  code, so there is no protocol to parallel.
- **The two-layer head on a frozen encoder** (`freeze_<base>`). Her words: *"then no the two
  layer version doesn't need to stay"*. RidgeCV on the same frozen features beat it on logd
  for all four encoders.
- **dimenetpp**, as above.

### Kept despite losing

**molclr stays.** Her word: *"keep it"*. It is last of 21 methods on logd and below an
untrained SchNet on all four datasets, and it stays anyway, because the comparison is against
existing methodologies and a published pretrained model belongs on the comparison side whether
it wins or loses.

### Which datasets

All eleven. Her words: *"I mean it's a single training task for each, why not all?"*. One
network per blueprint and one blueprint per dataset: logd, caco2, herg_ki, herg_ic50,
adme_hlm, adme_rlm, adme_mdr1, chembl_qsar_d2, chembl_qsar_fxa, chembl_qsar_mpro, qm9.

### The October results on Seagate

Rerun. Her words: *"no i want it rerun"*. No number from
`/Volumes/seagate/kirby_analysis_2026-10-08/` is published. Anything needed from that material
is measured again on the server.

### The published models' own retraining

Last in the ledger, only if there is time. Her words: *"but at the end of the ledger if there's
time"*. The main comparison uses each published model's released checkpoint as its authors
trained it.

---

## 4. The order of operations

Her words: *"pretraining-specific hybrid search -> take the best feature set and fix it ->
pretrain -> (fine-tune) -> test"*.

1. A hybrid search per dataset with mordred, graph_kernel and dimenetpp out of the candidate
   list. Budgets are that dataset's existing list in `tests/experiments/decided_grid.json`,
   narrowed from `GENERAL_BUDGETS = [10, 25, 50, 100, 250, 500, 1000, 2000]`. For the GraphMVP
   parallel, a 3D-only search and a 2D-only search at one shared budget.
2. Take the best-scoring blueprint from that search and fix it. It never changes again.
3. Build that blueprint's features on the pretraining molecules, through
   `apply_feature_selection`.
4. Pretrain the network on those features, at each of the three fractions hidden.
5. Fine-tune on her dataset, for the scenarios that fine-tune.
6. Test on her dataset with her scaffold folds.

---

## 5. What has to be written

None of this exists in the repository today.

- **A ZINC15 download**, for the 11,000,000-molecule set, and **a ChEMBL compound
  download** for the 2,084,472-molecule set. Neither exists. Checked on the server
  2026-12-17: the only file in `$KIRBY_CACHE_DIR/chembl/` is
  `chembl_raw_CHEMBL240_IC50.csv`, 1,389,026 bytes, which is the hERG target's
  bioactivity rows alone. The line here before said ChEMBL was already downloaded;
  that was this per-target cache, not a compound corpus.
- **An unlabelled set of molecules.** All six sets in `src/kirby/datasets/pretrain_corpora.py`
  carry a measured ChEMBL activity, and only her own parallel needs a label. Every published
  model she compares against pretrained on unlabelled molecules.
- **Hiding features of a hybrid.** Nothing in `src/kirby/` masks a feature matrix.
- **The four parallels' objectives.** Only her own, predicting a measured ChEMBL activity, is
  wired, at `pretrain_chembl_dnn.py`. The GROVER, ChemBERTa, GraphMVP and hidden-features
  objectives are described in `PRETRAINING_ON_HYBRID_INPUT_2026-12-09.md` section 6, with the
  commit, file and line of each published implementation.
- **The two new steps in the experiments ledger.** See section 7.

---

## 6. The ChemBERTa limitation, which every write-up must carry

ChemBERTa was pretrained by its authors on 77,000,000 PubChem molecules. This experiment runs
its objective, predicting 200 RDKit descriptors, on 11,000,000 molecules.

Her instruction, 2026-12-15: *"I'm okay with that cut, but then the documentation needs ot make
CRYSGTAL CLEAR that the chemberta comparison (or whatever it is) is slightly flawed"*.

Why the cut was taken: 77,000,000 molecules is 10 jobs of 7 days at 8 cores — her entire limit
for one pretraining — and 616 GB of features, against 189 GB free on `/data/stat-ecr`.

What it means when the numbers are read: a ChemBERTa parallel that loses may be losing on the
molecule count rather than on the objective, and this run cannot tell those two apart.

The same note is already a comment above `CORPUS_DEFINITIONS` in
`src/kirby/datasets/pretrain_corpora.py`. It has to appear again in any figure caption, table
or section that reports a ChemBERTa parallel number.

---

## 7. What gets added to the experiments ledger

The ledger is `tests/experiments/papers/plan.py`. Today its steps per dataset are
`reps`, `search_pruned`, `search_fast`, `search_full`, `paper2`, `paper3`,
`paper3_noise_rest`. Search steps have one unit per outer fold and `n_outer_folds()` is 5.
The gate is `<run>/RUN_SETTINGS.json`, whose `open` block names which steps may start, and
which **only Adelaide edits**.

Two steps are added.

**The mordred-free search.** A fourth entry alongside `pruned`, `fast` and `full`, giving a
step with one unit per outer fold per dataset, like the other search steps. It writes no
result file — searches land in the hybrid cache, and `result_file` returns `None` for them.

**The pretraining step, beside `paper2`.** Her words: *"alongside paper 2"*. It is gated, it
waits on the mordred-free search's folds, and its units each write one result file. The
experiment has **no name from her**, so until she names one it is called by what it computes.

---

## 8. The server

8 cores per job and up to 7 days, with no more than 10 jobs per pretraining. Her words: *"I
don't want more than 10 jobs per pretraining"* and *"I can go up to 7 days, it'll sit longer in
the queue but that's fine"*. Runs are local or `srun`, never `sbatch`. Never ssh or scp; never
`du`; never `find` on the server.

Build cost on 8 cores, measured 2026-12-14. One row is one representation list; the column is
hours per million molecules.

| representation list | hours per million molecules |
|---|---|
| the whole list | 108 |
| mordred alone, inside that 108 | 88 |
| the list with mordred removed | 20 |

So every row of section 3's table is 2 jobs or fewer once mordred is out.

Storage at a 2,000-feature budget in float32: 17 GB at 2,084,472 molecules, 88 GB at
11,000,000. `df -h /data/stat-ecr` on 2026-12-15 reported 10 TB total, 189 GB free, 99% full.
**Space has to be cleared before the first pretraining job**, and that cleanup is a separate
piece of work Adelaide is handling.

One build serves every parallel on the same molecules: each representation is cached as one
file per representation, keyed by a SHA-256 of the joined SMILES list, one row per molecule in
that list's order. So all parallels on the 2,084,472 ChEMBL molecules share one build. Fix each
molecule list and write it down before the first job, because reordering it rebuilds
everything.

---

## 9. Smoke test before anything long runs

Nothing below is a result. Each one is time-boxed and run at normal settings, never shrunk.

1. The mordred-free search on one dataset, one outer fold, smallest budget — confirm it
   returns a blueprint and that blueprint carries no mordred, graph_kernel or dimenetpp.
2. `apply_feature_selection` with that blueprint against 1,000 ChEMBL molecules outside her
   eleven datasets — confirm the width equals the blueprint's budget, and confirm it raises
   when a representation is removed.
3. Hiding features at 0.30 on those 1,000 molecules — confirm the input is twice the budget
   wide and that every hidden slot holds 0 with its flag set.
4. One pretraining of 2 epochs on those 1,000 molecules, then fine-tuning on one dataset's
   one fold — confirm the weights load and the width is accepted.
5. The ledger: claim one unit of each new step and confirm the gate holds it when the settings
   file does not list it as open.

Record anything slow with the hours it took and why.

---

## 10. Still open

- **The experiment's name.** Adelaide has not named it. Call it by what it computes until she
  does, and never carry one of her existing names onto it.
- **Her collaborator's datasets, encoders and pretrained models.** She chose to skip asking
  (2026-12-15), so nothing waits on it.
