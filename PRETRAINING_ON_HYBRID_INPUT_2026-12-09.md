# Pretraining on a hybrid input — what is settled, what is open

Started 2026-12-09. Holds (1) the statements Adelaide made in the 2026-12-09 chat,
(2) the published work that pretrains on fingerprints rather than SMILES or graphs,
(3) the per-encoder parallels she named and the state of each in this repository,
(4) the open items she raised.

Nothing here is a decision unless it is quoted from her. Every repository claim names
the file it was read from. Every literature claim names the paper.

---

## 1. Her statements, 2026-12-09

Quoted verbatim.

**The input pipeline.**
> "The way it would work is it would take in smiles, convert to all the component base
> represnetations, and based on the recipe use that custom hybrid input"

**The constraint she identified herself.**
> "The one caveat with hybrids for pretraining is that I'd need to settle on a 'best
> recipe' and stick with that throughout pretraining and beyond. Does that make sense?
> Like it won't be the same hybrid process. Any fine-tuning or using the pretrained
> models for prediction or any downstream tasks would have to stick with that recipe"

Her word in chat was "recipe". `VOCABULARY.md` line 32 says write **blueprint**, never
"recipe", so this file says blueprint.

**Open, in her words.**
> "I don't know how I'd chooes that recipe"

**Her hypothesis.**
> "I have a suspecion this will beat out other pretrained models"

**Cut.**
- Molecule images as a pretraining input: "molecule images are too complicated for me".
- molclr: "molclr feels a bit complicated, unless it's a standout result anywhere skip it".
  Standout check not yet done — see open item 11.

**The parallels she named.**
> "- predict 200 RDKit descriptors (parallel to chemberta) - but then on what datasets?
> same as chemberta (is that even computationally possible?)
> - grover and graphmvp parallels perviously defined
> - molformer, chembert, and selformer if they're working. I may be hallucinating myself,
> but I seem to remember having issues with selformer?"

### Why one fixed blueprint is forced

`src/kirby/hybrid.py` lines 920-930 build a hybrid by indexing each representation's
matrix and stacking the pieces:

```
for rep_name, indices in selected.items():
    train_parts.append(rep_dict_train[rep_name][:, indices])
...
return np.hstack(train_parts), np.hstack(val_parts)
```

So a hybrid is a fixed-width numeric matrix, and the blueprint is a per-representation
list of feature indices. A pretrained network's first layer has one width.
`src/kirby/models/dnn_pretrained.py` line 87 raises when `input_dim` differs from the
saved network's. So one blueprint equals one input width equals one saved network file.
Changing the blueprint means pretraining again. Her caveat is correct as stated.

This is the same shape as the thing she named "one fixed hybrid blueprint reused across
every model and fold" on 2026-11-04. There the blueprint came from no search of its own.
Here the question of where the blueprint comes from is open item 1.

---

## 2. Published work that pretrains on fingerprints, not SMILES or graphs

Four works were found. Read 2026-12-09 from the arXiv HTML renderings.

### DELBERT and DELBERT-2 — fingerprints alone

[DELBERT-2, arXiv 2611.00281](https://arxiv.org/html/2611.00281), Bing Hu, Sun Sun,
Shaik Salman Basha, Anita Layton, Helen Chen. ICML 2026. v1 dated 2026-10-30.
[DELBERT](https://www.iclr.cc/virtual/2026/10021569), Seyed-Ahmadi et al., ICLR 2026
Workshop on Machine Learning for Genomics Explorations.

- **How a fingerprint becomes transformer input.** Quoted: *"we represent each active bit
  as a discrete token fp_pos_val, where fp is the fingerprint type, pos is the active bit
  index, and val is its value."* Figure 1 caption: *"each active bit at position pos in
  fingerprint type fp becomes a discrete token fp_pos_val."* The sequence is
  variable-length. Vocabulary size not stated.
- **Fingerprints used.** ECFP4, ECFP6, FCFP4, FCFP6, AtomPair, TopTor, MACCS. Radii given
  only as "diameter 4 and 6". Bit lengths not stated. The text names 7 families; Section
  3.2 and Appendix B say 8 and the eighth is never identified.
- **Objective.** Masked language modelling, 15% uniform random masking, 20 epochs,
  entirely self-supervised. Binding labels are not used in pretraining.
- **Pretraining molecules.** About 2,500,000 molecules from public DNA-encoded-library collections in the
  AIRCHECK database. Fingerprints only, because *"AIRCHECK releases only precomputed
  molecular fingerprints"*, so SMILES are not available to them.
- **Model.** ModernBERT encoder, 12 layers, hidden size 1024, 16 heads, feed-forward 1152,
  about 100,000,000 parameters. Fine-tuned with LoRA rank 8.
- **DELBERT v1** was about 70,000,000 parameters, 16 layers, hidden size 640, four
  fingerprint families (ECFP4, FCFP6, AtomPair, TopTor), pretrained per target on about
  500,000 molecules for 100 epochs.
- **Gain over no pretraining.** Enrichment factor at top 100 molecules: DELBERT-2
  13.28 ± 3.72, the same transformer with no pretraining 12.36 ± 3.75, a LightGBM ensemble
  12.69 ± 3.11. Paired t-test p = 0.040. The two spreads overlap across most of their range.
- **No comparison against a SMILES-input or graph-input pretrained model.** ChemBERTa,
  Mol-BERT and MoLFormer appear in related work with no numbers.
- Future work in their own words: *"Future work should explore multi-modal architectures
  that jointly model SMILES strings and fingerprints."*

### ChemFLM and HiFi-Mol — fingerprints joined to SMILES

[HiFi-Mol, arXiv 2609.15611](https://arxiv.org/html/2609.15611v1), CIKM 2026.

**ChemFLM is the fingerprint encoder HiFi-Mol starts from, not a method of its own.**
HiFi-Mol describes it as *"a ModernBERT-based fingerprint language model"*, citing
Warner et al. 2025 for ModernBERT and Seyed-Ahmadi et al. 2026, which is the DELBERT
paper. So ChemFLM is the same family as DELBERT. ChemFLM is a ModernBERT large encoder,
12 layers, hidden size 1024, pretrained on 4,400,000 molecules from AIRCHECK, ChEMBL and
MOSES, masked language modelling, about 500 GPU hours on one RTX 4090. ChemFLM is not
mentioned anywhere in the DELBERT-2 paper.

- **Tokenization, same scheme as DELBERT.** Definition 2: *"For each active entry in
  family R_k, we construct a discrete token t_p = <fp_name_index_value> encoding its
  fingerprint type, bit index, and count value."*
- **Not fingerprints alone.** The joint input is `[SMILES tokens || fingerprint tokens]`
  with a segment embedding marking which part each token came from. Their words:
  *"masked language modeling over joint SMILES-fingerprint token sequences"*, and
  *"a masked sequence is constructed by randomly replacing 15% of joint tokens with a
  mask token."* So HiFi-Mol does **not** remove SMILES; DELBERT-2 does.
- **Seven fingerprint families**: ECFP4, ECFP6, FCFP4, FCFP6, ATOMPAIR, TOPTOR, MACCS.
  Bit lengths and radii not stated.
- **Two views, concatenated**: a hierarchical graph view and the fingerprint view. 3D
  coordinates are used only as pretraining supervision, never as a downstream input.
  Fusion is two 2-layer projections to 128 features each, then concatenation.
- **The fingerprint-only variant beat every graph baseline on average.** Mean ROC-AUC over
  8 classification datasets: HiFi-Mol both views 76.15, fingerprint view alone
  (HiFi-MolFP) 74.90, graph view alone (HiFi-MolGraph) 74.23, MolCLR 74.10, GraphMVP 71.67,
  Mole-BERT 70.98, AttrMask 70.36, GraphCL 70.42, HiMol 70.30, MGSSL 70.23, ContextPred
  70.19, JOAOv2 69.99, InfoGraph 67.72, GPT-GNN 67.14, MoleculeSDE 71.81. Scaffold split,
  mean over 3 seeds.
- **Per-dataset split in the paper's own words**: graph-only wins BBBP, Tox21, ToxCast and
  BACE; fingerprint-only wins HIV, MUV, ClinTox and SIDER.
- **Those eight datasets are all MoleculeNet, and the three regression datasets are ESOL,
  FreeSolv and Lipophilicity.** The standing rule is no MoleculeNet and remove ESOL.
  **Exception granted 2026-12-09, her words: *"I can make an exception for a direct
  comparison to a published benchmark - this is okay"*.** So a MoleculeNet dataset may be
  run, but only inside a direct comparison against a published number on that same
  dataset, never as a dataset of this thesis in its own right. Which of the eleven
  published numbers above are worth reproducing against is open item 18.

### A fingerprint-input autoencoder as a published baseline

[arXiv 2605.10722](https://arxiv.org/pdf/2605.10722v1) pretrains graph isomorphism
networks to predict hashed ECFP bit vectors, improving out-of-distribution QSAR on five
of six Biogen benchmarks. Its own stated baseline: *"pretrained an autoencoder of equal
parameter count to reconstruct ECFP bit vectors"* — fingerprint input, fingerprint target.
Abstract and tables not read.

### Descriptor-target pretraining, 2017

[ChemNet, arXiv 1712.02734](https://arxiv.org/abs/1712.02734), Goh et al., PNNL.
Pretrained a deep network on ChEMBL supervised with computed molecular descriptors as the
labels, then fine-tuned on other QSAR and QSPR tasks. Input is a molecule image
(Chemception CNN) or SMILES (SMILES2vec), not a fingerprint. Reported to exceed existing
Chemception models on Tox21, HIV and FreeSolv. Molecule images are cut (her words,
section 1). Abstract and tables not read.

### One contrary result

[LeJEPA, arXiv 2609.04261](https://arxiv.org/pdf/2609.04261) argues masked reconstruction
forces a model to capture fine input detail that is not always useful downstream. In its
own benchmark a plain ECFP4 fingerprint scored 0.807 against its pretrained graph encoder
at 0.788. Benchmark name, metric and split not read.

### How the published fingerprint work differs from the hybrid

Two things that disagree, and they disagree in three ways.

A hybrid, per `src/kirby/hybrid.py` lines 920-930, is a fixed-width numeric matrix: every
molecule has the same number of features, and the blueprint is a list of feature indices.

DELBERT, DELBERT-2 and ChemFLM build a variable-length sequence of discrete word-like
tokens, one token per on-bit, where the token string carries the fingerprint family, the
bit index and the value.

1. **Width.** Fixed for a hybrid, variable per molecule for the published work.
2. **Feature identity.** A hybrid feature is a number at a position. A published token is a
   vocabulary entry, so bit 1523 of ECFP4 is a different word from bit 1524.
3. **Off bits.** A hybrid carries the zeros. The published work drops them entirely, since
   only active bits become tokens.

Consequence: these papers are precedent for "pretraining whose input is a fingerprint and
not a SMILES or a graph", but they are not precedent for "pretraining whose input is a
fixed-width hybrid feature matrix", and none of their code can be reused unchanged. Also,
none of them selects features. DELBERT fixes four families, DELBERT-2 and ChemFLM fix
seven, 2605.10722 fixes ECFP. Not one lets a search choose which representations and which
features enter the pretraining input at a budget.

---

## 3. The parallels she named, and the state of each

One row is one published encoder she already uses. Checkpoints read 2026-12-09 from
`src/kirby/representations/molecular.py`.

| encoder | checkpoint pinned in her code | its pretraining input | its pretraining objective | needs modification to take a hybrid? |
|---|---|---|---|---|
| chemberta | `DeepChem/ChemBERTa-77M-MTR`, hidden 384 | SMILES token indices | predict 200 RDKit descriptors | no — the target is computed from the structure, not taken from the input |
| grover | `grover_large.pt` / `grover_base.pt` | atom-and-bond graph | graph-level task predicting which of 85 RDKit functional groups are present | no — same reason |
| graphmvp | `GraphMVP.pth`, 300 features | 2D graph and 3D conformer | pull the 2D and 3D views of one molecule together | no — she already has a 2D feature block and a 3D block (usrcat, pharmacophore3d, coulomb_matrix) |
| molformer | `ibm/MoLFormer-XL-both-10pct`, rev `7b12d946c181a37f6012b9dc3b002275de070314`, 768 features | SMILES token indices | hide tokens, predict them back | yes — hide features, predict them back |
| chembert | `jonghyunlee/ChemBERT_ChEMBL_pretrained`, 256 features, 8 layers, ChEMBL33 | SMILES token indices | hide tokens, predict them back | yes — same |
| selformer | `HUBioDataLab/SELFormer`, 768 features | SELFIES token indices | hide tokens, predict them back | yes — same |
| molclr | `pretrained_gin`, 512 features | atom-and-bond graph | two corrupted copies of one molecule pulled together | cut unless standout, her words |

**The one hard constraint, which she agreed with on 2026-12-08:** no published checkpoint
can be continued from, because every one of these has a first layer shaped for token
embeddings or for atom-type lookups. Her words: *"published checkpoints rely on inputs I
can't use."* Every parallel is a fresh network trained from random initialization.

### Is selformer working? Yes. Her memory maps onto two real findings.

Read 2026-12-09 from `PRETRAINING_EVIDENCE_2026-11-25.md` and `REP_PRUNING_LOG.md`.

Frozen SELFormer produces 768 features and real scores on every dataset it appears in.
`validity_summary.md` has it at +0.475 to +0.874 spearman across datasets. It is not broken.

Two things she may be remembering:

1. **SELFormer fine-tuning lost everywhere.** `PRETRAINING_EVIDENCE_2026-11-25.md` line
   173: *"Excluded everywhere as worse on all datasets: all ChemBERTa fine-tuning, all
   SELFormer fine-tuning, all freeze-head."* On the three-dataset table there,
   `selformer_frozen` is 0.6554 / 0.3541 / 0.6662 while `selformer_lora` is 0.7613 /
   0.3590 / 0.7329 and `selformer_freeze_head` 0.8789 / 0.3763 / 0.7510 — the metric
   direction and dataset names for that table have not been re-read, so do not quote these
   numbers without opening it.
2. **selformer was cut from most dataset pools.** `REP_PRUNING_LOG.md` lines 173-176 cut it
   from adme_hlm, adme_mdr1, adme_rlm and herg; lines 175, 186-187 keep it in qm9, kiba and
   bindingdb_kd.

**What is actually broken**, same file line 175: `grover_ft`, `gp_molformer` (NaN),
`antiberty_ft` (R² -166,000,000). Note that `grover` **fine-tuning** is the broken one.
Frozen GROVER is the opposite: line 164 of that file says *"Frozen GROVER is first on all
three datasets."*

---

## 4. Open items she raised

Numbered for reference. Each says what has to be settled and what the candidate values
are, where candidates exist. None is decided.

**1. Where the one blueprint comes from. DECIDED by her 2026-12-14.** There is no one
blueprint. Each dataset's own search supplies that dataset's blueprint, and one network is
pretrained per blueprint. Her words, answering whether the HOMO-LUMO gap and alpha share a
pretrained network: *"One pretrained network per blueprint"*. Her words before that question
was put: *"I don't know how I'd chooes that recipe"*.

What a search outputs, read 2026-12-14. `find_best_hybrid.py:1448` defines `class Blueprint`
and its fields are settings: `reps`, `allocation_method`, `importance_method`, `budget` and
the rest. One search gives one of those. Two per-fold fields sit beside those settings: `kept_augmentations` at
`:1528` and `allocation_per_fold` at `:1536`. The code marks both as "DATA, not part of the
recipe". So a blueprint does not vary fold to fold.

The feature identities are a separate object. `create_hybrid` returns `feature_info` holding
`selected_indices` for each representation, and `apply_feature_selection`
(`src/kirby/hybrid.py:5695`) applies those stored indices to any new set of molecules. So one
fit hands the same features to the pretraining molecules and to every fold of that dataset.

Counts that follow from her decision. Eleven datasets means eleven pretrained networks. The
HOMO-LUMO gap, mu and alpha are three separate datasets in the experiments ledger
(`tests/experiments/papers/plan.py` `PAPER3_DATASETS`), so those three are three searches,
three blueprints and three networks. No network crosses from one dataset to another.

Candidate sources considered before the decision, kept as history, none costed:
   - a hybrid search run on the pretraining molecules themselves, scored against `pActivity`
   - a hybrid search run on one of her downstream datasets, then carried over
   - a hybrid search run on every downstream dataset, with the features that recur taken
   - a blueprint fixed by hand from the representations that win solo

**2. Whether the search runs on the pretraining molecules or on her own dataset. CLOSED
2026-12-14 by her decision on item 1 above.** The search runs on her own dataset. One network
is pretrained per blueprint, and a blueprint is one dataset's own search output, so the
pretraining molecules are never searched. They receive that dataset's stored
`selected_indices` through `apply_feature_selection` instead.

**3. Which molecules the network pretrains on.** `src/kirby/datasets/pretrain_corpora.py` lines 57-64 has
six wired sets: human_chembl, rodent_chembl, mammalian_chembl, multispecies_chembl
(all ChEMBL), human_microsomes (adme_hlm), microsome_all (adme_hlm + adme_rlm). Every one
carries a `pActivity` label. `compose` defaults to 500,000 compounds per species and 200
targets. Every one of the ten published encoders she uses was pretrained with no measured
property at all, so matching them means an unlabelled set of molecules, which is not
currently wired.

**4. What "equivalent to chemberta" means, and whether it is computationally possible.**
Her question: *"on what datasets? same as chemberta (is that even computationally
possible?)"*. Three meanings, with the measurements taken on this laptop on one core on
2026-11-28:
   - **Same molecules, 77,000,000.** Fingerprinting at ecfp4 1.65 ms per molecule is about
     250 h on one core, about 5 h across 48. The 256-128-64 network at 0.437 s per epoch
     per 20,000 molecules by 2048 features is about 28 min per epoch at 77,000,000, so
     about 93 h for 200 epochs on this laptop's processor. GPU figure not measured.
   - **Same model size.** A 6-layer transformer at hidden 384 against a 256-128-64
     network. Parameter counts not checked.
   - **Same compute.** Not measured for ChemBERTa.
   The literature points at compute rather than molecule count. No value chosen.

**5. One molecule count per dataset.** Carried over, still open.

**6. Which representations enter the candidate list for the blueprint. DECIDED by her
2026-12-15.** Her word: *"yes"*, to the whole representation list minus three. Out: mordred
by her decision on item 7, `graph_kernel` because its width depends on which molecules it
sees (546 features on 200 molecules, measured 2026-12-14, so the blueprint's width would not
be fixed), and `dimenetpp` as broken by her decision on item 12. Everything else stays, at 20
hours per million molecules on 8 cores for the whole list together.

**Earlier notes.** For the chemberta
parallel specifically, the list reduces to six substructure fingerprints because pdv,
desc208 and mordred all overlap the 200-descriptor target: ecfp4 2048, maccs 167, avalon
2048, atom_pair 2048, top_torsion 2048, rdkfp 2048, about 10,400 features in total.
`graph_kernel` is excluded because its feature space is discovered from the molecules it
is given. The target-leakage rule: whichever descriptor builder is the target cannot sit
in the pretraining input. For the grover and graphmvp parallels the list has not been
worked out.

**7. Whether mordred stays in the candidate list. DECIDED by her 2026-12-15: a separate
search runs with mordred excluded.** Her words: *"yes let's do the search without mordred,
that will have to be added to the experiments ledger"*. The pretraining blueprint comes from
that search, not from a finished search with mordred removed afterwards. A new search step
per dataset is added to `tests/experiments/papers/plan.py`, which today runs reps,
search_pruned, search_fast, search_full, paper2 and paper3.

Why cost alone did not decide it: mordred is 88 of the 108 hours per million molecules on 8
cores, and it is also the best classical representation for several models on logd, herg,
adme_hlm, adme_rlm, adme_mdr1 and qm9.

**Earlier measurements.** 2,547 ms per molecule, 1613 features,
354 h per 500,000 molecules on one core. Built once on the server, it is affordable. The
unmeasured number that would settle it: how often mordred features survive a budget split
when the budget is small.

**8. The downstream models for the carried-weights scenarios. DECIDED by her 2026-12-15:
networks only.** Her words: *"don't include the non-weighted models"*. CatBoost and GP do not
appear in scenarios 3 and 4, because neither has weights to carry. The DNN is the model that
is pretrained, and the same DNN trained from scratch on her dataset is the floor it is
compared against. A tabular transformer such as FT-Transformer, TabNet or VIME is the other
candidate she accepted as fitting a fixed-width feature vector; a CNN or a sequence model is
not, because the hybrid's features have no ordering.

**Earlier notes.** Carried over, still open.

**9. Whether both feature-carrying routes still hold. DECIDED by her 2026-12-15.** Her
words: *"yes a stored choice is the correct way to do it"*. The features carry by applying
the stored choice from her own dataset's search to the pretraining molecules. The second
route, a separate search on each side with a first layer keyed by feature identity, is not
taken.

**Evidence recorded 2026-12-14.** Written as prose, because none of what follows is a number of one unit. The two routes
are set out in `PRETRAINING_PLAN_2026-11-27.md:574-586`.

The first route carries the exact features that one fit selected.
`apply_feature_selection(new_reps, feature_info)` takes the stored pairs of representation
name and feature index straight onto new molecules. Re-read 2026-12-14: it raises
`ValueError` when a representation named in `feature_info` is missing from the new molecules
(`src/kirby/hybrid.py:5730`), and again when a stored index exceeds the new matrix's width
(`hybrid.py:5737-5741`). Width is identical by construction, so the first layer needs no
change. That route still holds.

The second route re-runs the blueprint separately on each set of molecules, so the pretraining
molecules and each fold choose their own features. That route needs a first layer keyed by
feature identity, and no such layer exists. A feature's identity is the pair of representation
name and integer index into that representation's own full feature matrix, written at
`hybrid.py:2669-2673` and re-read 2026-12-14. Order inside one representation is
importance-descending, `hybrid.py:2665`, so position in the matrix is not the identity. That
route holds only as a plan, not as code.

What today's measurement adds. `graph_kernel` returned 546 features on 200 molecules after its
own filter dropped 4,709 of 5,255 for sparsity (section 8.3). So index *j* does not name the
same feature on two sets of molecules, and `graph_kernel` is out of both routes rather than
only the second.

Her decision on item 1 does not close this item. One network per blueprint settles which
blueprint is used, not how that blueprint's features reach the pretraining molecules.

**10. Whether `freeze_<base>` stays in the fine-tuning family. DECIDED by her 2026-12-15:
it is cut.** Her words: *"then no the two layer version doesn't need to stay"*. A frozen
encoder with a two-linear-layer head trained on its output does not run. RidgeCV on the same
frozen features stays.

Her decision followed the logd RMSE pair for each encoder, lower better: molformer 0.6209
against 0.5730, chemberta 0.8765 against 0.6219, selformer 0.8789 against 0.6554, chembert
0.8583 against 0.6785. The two-layer head loses to RidgeCV on the identical frozen features
for all four encoders.

**Evidence recorded 2026-12-14.** The file is `src/kirby/finetuning/molecular_freeze.py`, not
`src/kirby/representations/molecular_freeze.py` as an earlier draft of this document said.
That path does not exist.

Lines 71 and 72 set `requires_grad = False` on every parameter of the loaded backbone. Lines
75-80 then build a regression head of two linear layers, and only that head trains. So
`freeze_<base>` trains a head on frozen encoder features and does not fine-tune the encoder.

**11. Whether molclr is a standout anywhere. DECIDED by her 2026-12-15: molclr stays.** Her
words: *"keep it"*. The reason she gave is that the comparison is against existing
methodologies, so a published pretrained model belongs on the comparison side whether it
wins or loses. This overrides her 2026-12-09 condition, which was to skip molclr unless it
was a standout. molclr is not a standout: last of 21 methods on logd, below an untrained
SchNet on logd, caco2, herg and qm9, and in no dataset's representation list as of
2026-12-15.

**Evidence recorded 2026-12-14.** Her
condition for keeping it: *"unless it's a standout result anywhere skip it"*. molclr appears
in neither `validity_summary.md` nor `REP_PRUNING_LOG.md`. Every score found for it is in
`PRETRAINING_EVIDENCE_2026-11-25.md`, and they are below.

One row is one method on one dataset. The number is RMSE, lower better, RidgeCV on top of
frozen features, 5 folds grouped by scaffold, from
`tests/results_server/comparisons/molecular_finetune_comparison.json` of 15 March 2026
(`PRETRAINING_EVIDENCE_2026-11-25.md:132-162`).

| method and dataset | RMSE |
|---|---|
| grover_frozen, logd | 0.4661 |
| molclr_ft, logd | 0.6902 |
| molclr_frozen (512), logd | 0.8865 |
| grover_frozen, caco2 | 0.3150 |
| molclr_ft, caco2 | 0.3592 |
| molclr_frozen (512), caco2 | 0.3688 |
| grover_frozen, herg | 0.6385 |
| molclr_frozen (512), herg | 0.7999 |
| molclr_ft, herg | 0.8133 |

Frozen GROVER is first on all three datasets, and `molclr_frozen` is third from last on logd
out of the eighteen methods in that table.

A second set of scores puts molclr behind an untrained network. In
`PRETRAINING_EVIDENCE_2026-11-25.md:36-44`, R² higher better, lightgbm: logd molclr 0.5627
against untrained SchNet 0.6290 and mhg_gnn 0.8043; caco2 0.2462 against 0.3390; herg 0.3850
against 0.4009; qm9 0.5678 against 0.5696.

molclr is ahead in exactly one place found. Line 359 of that file records adme_solubility with
an mlp, molclr 0.6559 against atom_pair 0.6006. adme_solubility has no entry in
`tests/experiments/dataset_policy.py`, so it is not one of the eleven datasets.

**12. schnet and dimenetpp. DECIDED by her 2026-12-15.** Her word: *"sure"*, to schnet run
with its published QM9 weights and dimenetpp cut. dimenetpp is cut as broken: no way to load
published weights exists for it, and its output is near-constant at about -0.01 R², so there
is no existing methodology for it to stand for.

**Evidence recorded 2026-12-14.** As registered, both
produce a randomly initialised network's activations, and `tests/find_best_hybrid_molecular.py`
lines 737 and 738 register both by name with no arguments.

The two differ in whether published weights can be loaded at all. `create_schnet`
(`src/kirby/representations/molecular.py:1785`) takes `pretrained_target`, a QM9 target index
from 0 to 11, and calls `SchNet.from_qm9_pretrained` at line 1839 when a value is passed. The
default is `None`, so the registered builder never passes one. `create_dimenetpp` has no
weight-loading path of any kind, so no argument makes it pretrained.

dimenetpp also produces near-constant output. `PRETRAINING_EVIDENCE_2026-11-25.md:46-48`
records it at about -0.01 R² everywhere.

**13. The encoder layer and pooling for the scenario-1 encoders. CHECKED 2026-12-14, decision
still hers.** Written as prose, because none of what follows is a number of one unit.

No builder in `src/kirby/representations/molecular.py` exposes a layer choice. Four of the
transformer encoders read `outputs.last_hidden_state` and average over the sequence with
padding excluded: chemberta at line 2481, molformer at 2572, selformer at 2669 and chembert at
2750. So the layer is the final one and the pooling is the mean, in all four, with no argument
that changes either.

graphmvp averages over the molecule's atoms. `create_graphmvp` (line 3298) imports
`global_mean_pool` from `torch_geometric.nn` and takes `emb_dim=300`, with no pooling argument.

grover is the one builder that does expose a pooling choice. `create_grover` (line 1977) takes
`fingerprint_source`, which is `'atom'`, `'bond'` or `'both'`, and the default is `'both'`.
Its docstring at lines 1997-1998 records that each source is a mean over that kind of
embedding. The measured width of `both` is 4,800 features.

smited and mhg_gnn expose nothing. `create_smited` (line 3556) takes `model_variant`, which is
`'light'` or `'large'`, and that selects the model rather than a layer. `create_mhg_gnn`
(line 2175) takes `n_features`, a batch size and two paths, and no pooling argument.

So the setting has one value in the code for every encoder but grover, which has three. Any
other layer or pooling needs code that does not exist today.

**14. Whether the October local results on Seagate are admissible. DECIDED by her
2026-12-15: they are rerun.** Her words: *"no i want it rerun"*. No October number is
published. Anything this experiment needs from that material is measured again on the
server, and the October files are design input only.

**Evidence recorded 2026-12-14.** The setting is `evidence_grade` in
`PRETRAINING_PLAN_2026-11-27.md:519-523`. The question is whether the local October c01, c02,
c13 and c22 numbers count as evidence, or only as design input.

The material is at `/Volumes/seagate/kirby_analysis_2026-10-08/`, 181 files. There are two
files per experiment, `<exp>.md` and `<exp>_tree.md`. `c01_tree.md` opens with 41 units of one
dataset and one condition each, 23 of them carrying a final file. Each result's `_meta` carries
`selection_scope`, beside `selection`, `fit_scope`, `hybrids`, `aug_condition` and
`outer_split`. The final files were written on 2026-10-06.

Two things bear on the decision and neither is a verdict. These were runs on this laptop, and
her standing rule records a local run as debug rather than a result. And these pages cover
datasets that include patient data, so they were not read past the structure above, and any
use of them has to leave those datasets out.

**15. Where it sits. DECIDED by her 2026-12-15: alongside paper2.** Her words: *"alongside
paper 2"*. The pretraining step runs beside paper2 in `tests/experiments/papers/plan.py`,
not after paper3. The mordred-free search of item 7 runs before it. The experiment still has
no name from her, so it is called by what it computes until she names one.

**Earlier notes.** relative to Papers 2 and 3 and
Sam's paper. Carried over, still open.

**16. Ask Sam** which datasets, encoders and pretrained models he is using. Standing item
from the original brief, not yet done.

**17. How a reasonable comparison is constructed. DECIDED by her 2026-12-15.** Her words:
*"but at the end of the ledger if there's time"*. The main comparison uses each published
model's released checkpoint as its authors trained it. Retraining those published models on
her own 2,084,472 ChEMBL molecules is the fair-but-expensive version, and it goes last in the
ledger, run only if time allows.

**Earlier notes.** Her words: *"how to design it
in a way where I can hopefuilly make a reasonable comparison to the parallels listed
above"*. The constraint from section 3 is that no parallel can continue from a published
checkpoint, so every parallel is a fresh network. That means the comparison is not
"her network against the published chemberta", it is "her network against a
from-scratch network trained on the same molecules with the same objective whose input is
SMILES tokens". Whether she wants that second network built is open.

**18. Which published benchmark numbers are worth a direct comparison.** Her exception,
2026-12-09: *"I can make an exception for a direct comparison to a published benchmark -
this is okay"*. The candidates are HiFi-Mol's eight MoleculeNet classification datasets
and three regression datasets (section 2), DELBERT-2's enrichment factor at top 100 on
four DEL targets, and the five of six Biogen benchmarks in arXiv 2605.10722. Each would
have to be run on the published split with the published metric. None chosen.

**19. How a continuous feature is hidden, for sub-scenario 5.** An earlier draft of this
file said no published method exists. **That was wrong, corrected 2026-12-09.** Hiding
features in a fixed-width numeric matrix and predicting them back is the standard
self-supervised objective in tabular deep learning. Searched 2026-12-09; secondary
sources only, the original papers not read.

**DECIDED BY HER, 2026-12-09.** A hidden feature's slot holds **0**, and a second 0/1
input per feature says whether that feature was hidden. Her words: *"okay i like 0"*, then
on the 0/1 input *"that sounds good"*. So the pretraining network's input width is twice
the blueprint's budget in features: the budget's worth of feature values, then the same
count again of 0/1 flags. `build_net` in `src/kirby/models/pretrain_chembl_dnn.py` takes a
flat list of numbers, so its shape does not change, only its input width.

Why 0 alone was not enough. Her features are standardised (`src/kirby/scaling.py:39`), so
0 is a feature's mean. Measured 2026-12-09 on the cached mordred and pdv features for
logd, caco2, herg_ki and qm9, standardised with `FeatureScaler`: exactly 0.0 occurs in
0.00% to 0.45% of real feature values, but values within 0.1 of 0 occur in 7.35% to
17.23%. A feed-forward network multiplies an input by a weight and cannot tell 0.0 from
0.04, so without the 0/1 flag roughly one real feature value in ten would be
indistinguishable from a hidden one.

What was rejected, with the reason. An out-of-range sentinel: standardising does not bound
the tail, and the largest absolute standardised value measured is 70.9 on logd mordred
against a 99.9th percentile of 4.6, so a sentinel far enough out of range is large enough
to destabilise the weighted sum. Negative infinity: a positive weight gives −inf, a
negative weight gives +inf, and their sum is NaN, so the loss is NaN on the first batch.
A learned list of numbers per feature, which is what ReMasker and TabTransformer masked
pretraining do: it works and is the closest parallel to MoLFormer's `[MASK]`, but it needs
a new layer in front of the network and at a 2,000-feature budget with lists 8 long the
first layer reads 16,000 numbers instead of 4,000.

The two published families for "what goes in the hidden slot". First, nothing special goes
in the slot: the feature's value is replaced with a value drawn from that same feature's
own distribution across the pretraining molecules, which is that feature's value taken from a
randomly chosen other molecule. The corrupted row still looks like a real molecule, and
the network predicts which features were corrupted and the original values of the
corrupted ones. That is VIME and SCARF, and the network is deliberately not told where the
holes are. Second, each feature's single value is first turned into a short list of
numbers, and a hidden feature's list is replaced by one shared list that the network
learns. [ReMasker](https://ar5iv.labs.arxiv.org/html/2309.13793) states it: a shared,
learnable mask token is the initial embedding of each masked value. The per-feature list
comes from SAINT and FT-Transformer. One TabTransformer masked-pretraining setup masks
continuous features this way with a loss that is mean squared error on the continuous
features plus cross-entropy on the binary ones. Searched 2026-12-09, secondary sources and
arXiv HTML renderings only; none of these repositories opened. None of the four was run on
molecules.

Candidate values. One row is one published method for corrupting a fixed-width numeric
matrix and training on it.

| method | how a feature is corrupted | what the network predicts |
|---|---|---|
| VIME | value drawn from that feature's own distribution across the pretraining molecules | two heads: which features were corrupted, and the original values of the corrupted ones |
| SCARF | the same corruption | contrastive: the corrupted row pulled toward the clean row |
| TabNet self-supervised | masking pretext task, construction differs from VIME | the masked entries |
| SubTab | not read | not read |
| binary features only | restrict the hybrid to ecfp4, maccs, avalon, atom_pair, top_torsion, rdkfp, about 10,400 features; hide a bit | the hidden bits. Her earlier idea: *"Like how I can do a binary hybrid by only feeding it binary features"* |
| drop sub-scenario 5 | — | — |

**The number that bears on the choice, and it argues against sweeping.**
[arXiv 2608.24381](https://arxiv.org/html/2608.24381v2) compared mask-and-recover, VIME,
SCARF and SubTab across 14 tasks at 10% labels with an identical encoder and reports no
significant difference between them. So one variant, not four.

Not measured: the downstream held-out score in each dataset's own metric from any of
these, against sub-scenario 2 on the same dataset and the same downstream model.

**DECIDED BY HER, 2026-12-10: it stays.** Her word: *"keep it"*. Her earlier question was
*"Should the MolFormer parallel just be excluded - it seems liek a bit of a stretch. Or
not?"*, asked while an earlier draft of this file said a continuous feature could not be
masked. That was wrong and item 19 above now settles how a feature is hidden, so the
ground for cutting it is gone. The three facts recorded at the time: First,
sub-scenario 5 was undefined an hour before this was written and is defined now, so the
"undefined" ground for cutting no longer applies. Second, MoLFormer, ChemBERT and
SELFormer share one objective and differ only in tokenizer and architecture, both of which
disappear on a hybrid input, so all three collapse into this one sub-scenario and
excluding it saves one sub-scenario rather than three. Third, sub-scenario 5 is the only
one where the hybrid is both the input and the target.

---

## 9. The molecules, the server shape, and what the implementing chat must not do

Written 2026-12-15 from her decisions of that day.

### 9.1 The hard rule, before anything else

**The molecules the network pretrains on are never the molecules of her eleven datasets.**
Two of the six wired sets break this rule and are therefore out: `human_microsomes` is
`adme_hlm` and `microsome_all` is `adme_hlm` plus `adme_rlm`, and those two are datasets the
experiment predicts on. Pretraining on them trains on the test molecules.
`multispecies_chembl` names the identical six species as `mammalian_chembl`, so it is the
same set twice.

A chat that pretrains on her own eleven datasets has produced nothing usable, and the error
is only visible days later. This paragraph exists so that cannot happen quietly.

### 9.2 What each parallel pretrains on

Every published model she compares against pretrained on **unlabelled** molecules. Not one
used a measured property. Counts, from the published sources, read 2026-12-15:

| model | molecules | source |
|---|---|---|
| MoLFormer, paper | 1,100,000,000 | ZINC + PubChem |
| MoLFormer, released checkpoint | about 100,000,000 | 10% of each |
| ChemBERTa-77M | 77,000,000 | PubChem |
| GROVER | 11,000,000 | ZINC15 + ChEMBL |
| MolCLR | 10,000,000 | PubChem |
| SELFormer | 2,084,472 | ChEMBL v30 |
| GraphMVP | 50,000 | GEOM, five conformers each |

Sources: MoLFormer `arxiv.org/pdf/2106.09553` and the IBM README; ChemBERTa-2
`arxiv.org/abs/2209.01712`; GROVER `arxiv.org/pdf/2007.02835`; MolCLR
`arxiv.org/pdf/2102.10056`; SELFormer `arxiv.org/pdf/2304.04662`; GraphMVP's 50,000 from its
own README, read 2026-12-10.

**DECIDED by her 2026-12-15.** Her words on the list below, after the ChemBERTa row was cut
from 77,000,000 to 11,000,000: *"this looks good"*, and *"I'm okay with that cut"*. mordred is
out of every row by her decision on item 7.

| parallel | what the network predicts | molecules |
|---|---|---|
| GraphMVP | the 3D feature block against the 2D feature block | 50,000 |
| SELFormer, MoLFormer, ChemBERT | the hidden features themselves | 2,084,472 |
| her own | a measured ChEMBL activity | 2,084,472 |
| GROVER | which of 85 functional groups are present | 11,000,000 |
| ChemBERTa | 200 RDKit descriptors | 11,000,000 |

**The ChemBERTa row does not reproduce ChemBERTa, and every write-up has to say so.**
ChemBERTa was pretrained on 77,000,000 PubChem molecules. This experiment runs its objective,
predicting 200 RDKit descriptors, on 11,000,000 molecules instead. Her decision of 2026-12-15:
*"I'm okay with that cut, but then the documentation needs ot make CRYSGTAL CLEAR that the
chemberta comparison (or whatever it is) is slightly flawed"*.

Why the cut was taken: 77,000,000 molecules is 10 jobs of 7 days at 8 cores, which is exactly
her whole limit for one pretraining, and 616 GB of storage against a quota that is not
checked. At 11,000,000 molecules the same row is 2 jobs and 88 GB.

What the flaw means when the numbers are read: a ChemBERTa parallel that loses may be losing
because of the molecule count rather than the objective, and that cannot be told apart from
this run. The MolCLR paper is the only evidence either way — it reported gains over supervised
learning at 10,000 molecules, down from 10,000,000.

Not wired, and needed before the GROVER and ChemBERTa rows can run: a ZINC15 download, which
both now need at 11,000,000 molecules. An unlabelled set of molecules is also not wired; all
six wired sets carry a measured ChEMBL activity.

### 9.3 The server shape, measured and decided 2026-12-15

Her words: *"I don't want more than 10 jobs per pretraining"*, and *"I can go up to 7 days"*.
Every submit line in the repository uses 8 cores. So one pretraining has 10 jobs of 168 hours
at 8 cores, which is 1,680 hours.

Build cost on 8 cores, from the per-molecule times measured 2026-12-14. One row is one
representation list; the column is hours per million molecules.

| representation list | hours per million molecules |
|---|---|
| the whole list | 108 |
| mordred alone, inside that 108 | 88 |
| grover alone, inside that 108 | 13 |
| the list with mordred removed | 20 |

So mordred in the list caps a pretraining at about 19,000,000 molecules, and the ChemBERTa
row at 77,000,000 molecules only fits with mordred removed. Storage at a 2,000-feature
budget in float32: 17 GB at 2,084,472 molecules, 88 GB at 11,000,000, 616 GB at 77,000,000.
The `/data/stat-ecr` quota is **not checked**, and 616 GB is the number at risk.

### 9.4 One build serves every parallel on the same molecules

Each representation is cached as one file per representation, keyed by a SHA-256 of the
joined SMILES list, one row per molecule in that list's order. So the build belongs to the
molecule set, not to the blueprint, and selecting features afterwards costs nothing.

Consequence: all parallels on the 2,084,472 ChEMBL molecules share one build of 225 hours on
8 cores, two jobs, not two jobs each. The three distinct molecule counts in §9.2 are three
builds. Changing or reordering the molecule list rebuilds everything, so each list is fixed
and written down before the first job runs.

### 9.5 Item 18, after her correction of 2026-12-15

Her words: *"the whole point of the parallels was that it had identical training to the
existing pretrained models so I could accurately compare industry standards"*. So the
comparison is internal: her network and the published models' released checkpoints are all
scored on her eleven datasets with her scaffold folds. No published table is needed for it.

Published numbers serve only as a check that her pipeline reproduces theirs, and two of her
datasets allow that: MoleculeNet's Lipophilicity, which is 4,200 molecules and is **not** her
logd of 5,028, and QM9, which MoLFormer published on directly.


### 9.6 The order of operations, confirmed by her 2026-12-15

Her words: *"pretraining-specific hybrid search -> take the best feature set and fix it ->
pretrain -> (fine-tune) -> test"*.

1. A hybrid search per dataset with mordred, `graph_kernel` and `dimenetpp` out of the
   candidate list. Budgets are that dataset's existing list in
   `tests/experiments/decided_grid.json`, narrowed from
   `GENERAL_BUDGETS = [10, 25, 50, 100, 250, 500, 1000, 2000]`.
2. Take the best-scoring blueprint from that search and fix it. It never changes again.
3. Build that blueprint's features on the pretraining molecules, by applying its stored
   representation-and-index pairs through `apply_feature_selection`.
4. Pretrain the network on those features.
5. Fine-tune on her dataset, for the scenarios that fine-tune.
6. Test on her dataset with her scaffold folds.

The budget is not chosen by the search out of nothing. `budgets` is a list passed in, and the
search scores every value in it; the best-scoring configuration names one of them.

### 9.7 The fraction of features hidden — three values run, decided 2026-12-15

Her question was whether to try several, and the cost says yes. The fraction changes only the
pretraining, not the feature build, and the build is shared, so each extra value costs one
network's training. One network is 3.6 hours at 200 epochs, so three values across eleven
datasets is 119 hours — inside a single 7-day job.

Values to run, and where each comes from. One row is one published method; the column is the
fraction of the input hidden.

| method | fraction hidden |
|---|---|
| MoLFormer, SELFormer, ChemBERTa, ChemBERT, all on SMILES tokens | 0.15 |
| SubTab, on tabular features | 0.20 |
| VIME released code, on tabular features | 0.30 |
| mask-and-recover comparison study 2026, on tabular features | 0.30 |
| SCARF, on tabular features | 0.60 |
| TabNet, on tabular features | 0.80 |

Run 0.15, 0.30 and 0.60: the token-masking value, the tabular masking value, and SCARF's.
SCARF's authors report performance stays stable across a range of rates, so this is not
expected to be a knife edge, and that claim has not been checked on a hybrid input.

Sources read 2026-12-15: VIME `github.com/jsyoon0823/VIME` and its NeurIPS supplement, SubTab
`proceedings.neurips.cc/paper_files/paper/2021/file/9c8661befae6dbcd08304dbf4dcaf0db-Paper.pdf`,
SCARF `arxiv.org/pdf/2106.15147`, the comparison study `arxiv.org/pdf/2608.24381`.

### 9.8 Which datasets get a pretrained network — all eleven, decided 2026-12-15

Her words: *"I mean it's a single training task for each, why not all?"*. One network per
blueprint and one blueprint per dataset, so eleven networks: logd, caco2, herg_ki, herg_ic50,
adme_hlm, adme_rlm, adme_mdr1, chembl_qsar_d2, chembl_qsar_fxa, chembl_qsar_mpro, qm9.


### 9.9 Three more decided 2026-12-15

**The GraphMVP parallel: two searches, one budget each.** Her words: *"can't I run a hybrid
search where it selects a set number of 3d features (inputting only 3d reps/views/augmented
features) and then a 2d search and use those together?"*. Yes, and it removes the problem
rather than patching it. The published work projects both groups to a shared width of 300
because its two groups differ in size. Two searches with the same budget give two groups of
the same size by construction, so no projection is needed and no width has to be invented.

The 3D-only search draws from `coulomb_matrix`, `usr`, `usrcat`, `pharmacophore3d`, `e3fp`,
`tda`, `schnet`, `unimol` and `unimol_v2`. The 2D-only search draws from the rest of the
list. `dimenetpp` is out by her decision on item 12.

**ChemBERT is dropped.** Her word: *"drop it"*. Its published checkpoint ships with no
training code, so there is no protocol to parallel. MoLFormer and SELFormer remain the
hidden-features parallels.

**How a hidden feature looks to the network: her version.** Her words: *"my version"*. Every
hidden feature's slot holds 0, with a second 0/1 input per feature saying whether that feature
was hidden. MoLFormer's split, where a tenth are left untouched and a tenth get a random
value, is not used; the flag already tells the network what was hidden.

### 9.10 The server has 189 GB free, measured by her 2026-12-15

`df -h /data/stat-ecr` reports 10 TB total, 9.9 TB used, 189 GB free, 99% full. The largest
molecule set in §9.2 needs 88 GB of features at a 2,000-feature budget, so it fits with about
100 GB to spare. One further run fills the filesystem, so space has to be cleared before the
first pretraining job.


## 5. What is missing before implementation, and the work that closes it

Read `PRETRAINING_PLAN_2026-11-27.md` in full on 2026-12-09. This section records what
that plan does and does not cover, because her question was whether the open items above
reach the end of planning. They do not.

### 5.1 What the plan already covers

- Four scenarios (§1), ten conditions A1-A4 and B1-B6 (§4), one settings file with 18
  keys (§3), six defects to fix before any condition runs (§2), the ledger placement as a
  new step after `paper3` (§5), the literature on supervised fingerprint transfer (§6),
  measured and unmeasured cost (§7), eight open questions (§8).
- Both feature-carrying routes, and the six places the identity-keyed first layer changes.

### 5.2 The scenarios, and the pretraining sub-scenarios inside them

Corrected 2026-12-09 after she rejected an earlier draft of this section. Her words:
*"this is one of many of one scenario"*. Pretraining on a hybrid is **not** a new scenario.
It is scenarios 3 and 4, which the plan already has. What the network is trained to
predict during pretraining is **one setting with five candidate values**.

**The four scenarios**, from the plan's §1, in her words.

1. **Pretrained encoder** — a published encoder's weights fixed, its activations used as a
   representation, the downstream model fitted from scratch.
2. **Fine-tuned encoder** — the encoder itself trained further on this dataset's
   molecules, so its activations change.
3. **Pretrained model** — a downstream network's weights carried over from a larger
   dataset, with no further training.
4. **Fine-tuned model** — those carried-over weights trained further on this dataset.

Scenarios 3 and 4 are the two that pretrain.

**The pretraining sub-scenarios.** One row is one thing the network can be trained to
predict while it is pretrained on the hybrid.

| sub-scenario | what the network predicts | needs a measured label? | state |
|---|---|---|---|
| 1 | `pActivity`, a measured activity from ChEMBL | yes | wired, `pretrain_chembl_dnn.py:142` |
| 2 | 200 RDKit descriptors — ChemBERTa's objective | no | not built |
| 3 | which of 85 RDKit functional groups are present — GROVER's objective | no | not built |
| 4 | the 3D feature block, contrasted against the 2D feature block — GraphMVP's objective | no | not built |
| 5 | the hidden features themselves: hide some features of the hybrid and predict them back — MoLFormer's, ChemBERT's and SELFormer's objective | no | not built, and blocked on open item 19 |

The settings file's `pretraining_label` key is `null` and the only value code accepts is
`pActivity`. So this setting exists in the plan with one candidate value. Sub-scenarios 2
to 5 are the other four candidates for it, and the plan describes none of them.

Sub-scenario 5 is the only one with an unsolved problem. See open item 19.

**Sub-scenario 5 needs one choice made, and the choices are published. Open item 19.**

MoLFormer hides a SMILES token and asks the network which token was there. The answer is
one entry from a vocabulary of a few thousand tokens, and the hidden slot holds a `[MASK]`
token that is not any real token.

Hiding a feature of the hybrid is not the same shape. For an ECFP4 bit the answer is 0 or
1. For a mordred feature such as molecular weight the answer is a number such as 342.4, no
number means "hidden" the way `[MASK]` does, and the answer has to be predicted rather
than picked from a list.

The tabular deep-learning literature already does this, and open item 19 lists the
methods. VIME's answer: replace the feature's value with a value drawn from that same
feature's own distribution across the pretraining molecules, then predict which features were corrupted
and what their original values were. So nothing needs inventing.

`grep -rn "mask" src/kirby/models/` has not been run.

### 5.3 The specification each parallel needs

Eleven items. None exists today for any parallel. A parallel is implementable when all
eleven are filled and every one of them cites either a line of published source code or a
line of this repository.

1. **Target construction.** The exact function, its arguments, and whether the target is
   standardized. For the chemberta parallel: which 200 descriptors, and ChemBERTa-MTR's
   own normalization, which is not yet read.
2. **Input and how it is corrupted.** Which representations, which budget, and for a
   hiding objective, what replaces a hidden feature and whether the objective predicts
   every feature or only the hidden ones.
3. **Architecture.** Layers, widths, activation, normalization, and what the representation
   is taken from after pretraining.
4. **Loss**, named with its reduction, and for a contrastive objective the temperature and
   the negative set.
5. **Optimizer, learning rate, schedule, batch size, epochs.**
6. **What the saved artifact holds.** The plan's §4 already says the identity list has to
   travel beside the `state_dict` along with the pretraining set's per-feature mean and
   spread. Each parallel states its own contract.
7. **How the weights reach a downstream model**, and which of the two carrying routes in
   the plan's §4 applies.
8. **The comparator.** No published checkpoint can be continued from (section 3), so the
   comparator is a fresh network on the same molecules with the same objective and a
   different input. Which input, and whether that network is built, is open item 17.
9. **Folds, metric and split** for the downstream scoring. Scaffold-group-aware, 3 to 5
   folds, no random splitting.
10. **Leakage control.** `compose(..., exclude_inchikeys=...)` in
    `src/kirby/datasets/pretrain_corpora.py` lines 174-226 is the existing route. Each
    parallel names which InChIKeys are excluded.
11. **Cost**, in hours, at the molecule count chosen, with the measurement it came from.

### 5.4 The published source that has to be read to fill item 1 to item 5

**DONE 2026-12-10. The six reads are in section 6 below, with the commit, the file and
the line for every value.** This table is left as written so the ask is still visible.

For each parallel, the objective has to be read from its own implementation, not from its
paper's prose. Checkpoints are the ones pinned in
`src/kirby/representations/molecular.py`.

| parallel | source to read | what is needed from it |
|---|---|---|
| chemberta | the ChemBERTa multi-task-regression training code behind `DeepChem/ChemBERTa-77M-MTR` | the 200-descriptor list and its order, whether targets are normalized and how, the loss and its reduction, the head's shape, optimizer and schedule |
| grover | the GROVER implementation behind `grover_large.pt` | how the 85 functional-group label is built per molecule, whether the graph-level task is multi-label with one loss per group, the atom and bond vocabulary tasks and whether they are separable from the functional-group task, the loss weighting |
| graphmvp | the GraphMVP implementation behind `GraphMVP.pth` | the contrastive and generative loss terms, their weighting, the temperature, what counts as a negative, and whether the 3D side is a target or an encoder |
| molformer | the MoLFormer implementation behind `ibm/MoLFormer-XL-both-10pct` | the masking fraction, the replacement scheme, whether masked positions only are scored, optimizer and schedule |
| chembert | the source of `jonghyunlee/ChemBERT_ChEMBL_pretrained` | the same four, and the ChEMBL33 preprocessing |
| selformer | `HUBioDataLab/SELFormer` | the same four, and the SELFIES tokenizer |
| molclr | `/Users/apunt/repos/MolCLR` — already read 2026-12-08: `config.yaml` temperature 0.1, 5 layers, embedding 300, representation 512; `dataset/dataset.py:112-113` masks 25% of atoms and 25% of bonds, drawn twice independently | nothing further unless open item 11 keeps it |
| smi-ted | `/Users/apunt/repos/materials/models/smi_ted` — already read 2026-12-08: `trainer.py:349-354` is `CrossEntropyLoss(ignore_index=-100)` on token identities plus `MSELoss()` on the set, encoder in `eval()` while the decoder trains | whether it is a parallel at all, since it was not in her list |
| the fingerprint-input precedent | DELBERT-2 and HiFi-Mol, read 2026-12-09, section 2 above | nothing further; their tokenization does not transfer to a fixed-width matrix |

### 5.5 The repository source that has to be read to fill item 6 to item 11

- `src/kirby/models/dnn.py` lines 112, 124, 185, 265 and the classifier twin at 307, 319,
  356, 422 — the network and what `fit` records.
- `src/kirby/models/dnn_pretrained.py` lines 47, 87, 97, 109-124 — the checkpoint contract
  and the per-feature scaling that already travels with weights.
- `src/kirby/models/pretrain_chembl_dnn.py` lines 75-82, 142, 219-220, 228, 241 — the one
  pretraining script that exists, its six accepted representations, its loss, and what it
  writes.
- `src/kirby/hybrid.py` lines 920-930, 2665-2673, 5724-5786, 6591 — how a hybrid is built,
  what a feature's identity is, and the two within-representation orders.
- Whether any masking of a feature matrix exists anywhere in `src/kirby/`. Not checked.

### 5.6 Completion test

Planning is finished when, for each parallel she keeps, all eleven items of section 5.3 are
filled with a cited value; when the pretraining conditions are written the way A1-A4
and B1-B6 are written in the plan's §4 (**corrected 2026-12-10: this said "the fifth
scenario", a framing she rejected outright — pretraining on a hybrid is scenarios 3 and 4**); when the settings file has a key for every new
choice and she has written a value into each; and when one cost figure in hours exists for
every condition at the molecule count chosen.

---

## 6. The six published implementations, read 2026-12-10

Provenance of this whole section. Every value below was read from source code on
2026-12-10. The code was fetched as raw text from `raw.githubusercontent.com`, or from
`huggingface.co/.../raw/main/`, at the commit named in each heading. Nothing was cloned and
nothing was run. No value here comes from a paper's prose.

Where a value is absent from the code, the row says **not stated in the code**. That absence
is itself a finding: the published work does not pin that setting, so she has to choose it.

Papers are deliberately not cited in this section. No paper was read on 2026-12-10, only
code. If she writes this up, the repository, the commit and the file and line are the
citable facts recorded here; the paper references have to be assembled separately.

This section closes §5.4. It does not close §5.3, because items 6, 7, 9, 10 and 11 of that
list are about this repository, not the published ones.

### 6.1 ChemBERTa multi-task regression — `seyonechithrananda/bert-loves-chemistry`, commit `695bc28`

The descriptor-target parallel. Pretraining entry point `chemberta/train/train_roberta.py`
with `--model_type=regression`.

One row is one of the eight settings §5.3 item 5 asks for, plus the four that describe the
target. The unit differs by row and is named in the value.

| setting | value | file and line |
|---|---|---|
| head on the encoder | two linear layers, 384 features in to 384, then 384 to the target count, ReLU between, dropout 0.1 before each | `chemberta/utils/roberta_regression.py:225-241` |
| loss | `MSELoss()`, no reduction argument passed | `roberta_regression.py:204-205` |
| target standardized | yes, z-scored | `roberta_regression.py:203`, `:218-219` |
| optimizer | not stated in the code | `chemberta/train/utils.py:95-102` |
| learning rate | 5e-5 | `chemberta/train/flags.py:117-122` |
| weight decay | not stated in the code | — |
| warmup | not stated in the code | — |
| learning-rate schedule | not stated in the code | — |
| batch size | 64 molecules per device, no accumulation | `flags.py:147-152` |
| epochs | 100 | `flags.py:135-140` |
| early stopping | patience 3, evaluated every 50 steps | `train_roberta.py:109` |
| the target | every name in RDKit's `Chem.Descriptors.descList` except `Ipc` | `compute_norms.py:22-24` |
| masking | none in this branch | `chemberta/utils/data_collators.py:8-35` |

Four facts sit outside that table because each of them decides something.

**No optimizer is constructed anywhere in the regression path.** `chemberta/train/utils.py`
lines 95-102 build a `Trainer` and pass it no `optimizers` argument, so whatever Hugging
Face's `Trainer` defaults to is what trained the published checkpoint. The same is true of
the weight decay, the warmup and the schedule: the three names appear nowhere in
`chemberta/train/*.py` or `chemberta/utils/*.py`.

**The labels are z-scored, not the model's output.** `roberta_regression.py:203` scales the
labels immediately before the loss, and the mean and spread of each descriptor travel inside
the checkpoint as `register_buffer`s, lines 145-152.

**The loss is one average over everything.** `roberta_regression.py:205` flattens both the
predictions and the labels to one dimension, so every descriptor and every molecule in the
batch enter a single mean. A descriptor with a wide spread after z-scoring therefore pulls
harder on the weights than a narrow one.

**The standardization is fitted on every molecule including the held-out ones.**
`compute_norms.py:26` reads the whole input file and lines 29-32 take the mean and
population spread over all of it; the train and eval split happens afterwards at
`chemberta/train/utils.py:218-222`. `create_pdv` in this repository carries a fixed defect
of the same shape. Its docstring at `src/kirby/representations/molecular.py:1015` records
that it used to call `StandardScaler().fit_transform(X)` on everything. That left held-out
disagreement up to 36.6 on hERG's 5-fold Murcko-scaffold GroupKFold.

**The target is not a list of 200.** It is whatever `descList` holds in the installed
RDKit, minus `Ipc`. The repository's own saved files hold 199 and 207 values. `pdv` in this
repository is a hand-written list of 200 names. So the two targets are the same procedure
with different RDKit versions underneath, and the count is a function of the environment,
not a published constant.

**Masked-language modelling and the descriptor target cannot be trained together in this
code.** One flag, `--model_type`, selects `mlm` or `regression`, and the regression branch
never builds a masked-language head (`chemberta/train/utils.py:37-82`). So the published
code offers no loss weighting for two objectives at once.

### 6.2 GROVER — `tencent-ailab/grover`, commit `40b6d97`

The functional-group parallel.

One row is one setting. The unit differs by row and is named in the value.

| setting | value | file and line |
|---|---|---|
| target | 85 functional groups, 0/1 presence | `grover/data/task_labels.py:17-33` |
| which RDKit call builds it | `rdDescriptors.RDKit2D(RDKIT_PROPS)` from descriptastorus | `task_labels.py:9`, `:50` |
| head | one linear layer, hidden width to 85 features out | `grover/model/models.py:137-183` |
| activation and dropout on that head | none of either | `models.py:169-183` |
| loss | `BCEWithLogitsLoss(reduction="mean")` | `models.py:219` |
| positive-class weighting | none | `models.py:219` |
| optimizer | Adam | `grover/util/utils.py:579` |
| weight decay | 1e-7 in the published command | `README.md:98` |
| learning rate | rises 2e-4 to 4e-4 over 2 warmup epochs, then decays geometrically to 1e-4 | `grover/util/scheduler.py:67-95`, `README.md:95-97` |
| batch size | 32 molecules | `parsing.py:276-277` |
| epochs | 30 by default, 3 in the published command | `parsing.py:274-275`, `README.md:94` |
| masked in the input | nothing | `grover/data/groverdataset.py:236` |

Two facts sit outside that table.

**Presence is a thresholded count.** `task_labels.py:53` takes the RDKit count for each of
the 85 groups and sets every non-zero count to 1. So the target does not say how many of a
group a molecule has, only whether it has any.

**Two more objectives train at the same time, and all three carry weight 1.0.** The other
two predict an atom's and a bond's context vocabulary, with
`NLLLoss(ignore_index=0, reduction="mean")` at `models.py:217`. `models.py:272-273` sums the
three at weight 1.0 each and adds branch-agreement terms at 0.1
(`grover/util/parsing.py:268-269`). So any attempt to run the functional-group objective
alone departs from the published training.

**GROVER hides nothing in its input.** Its 15% selection of atoms and bonds
(`groverdataset.py:186`, `:207`) only chooses which atoms and bonds get a non-zero *label*
for its vocabulary objectives. The molecular graph is built from the unmodified SMILES at
`groverdataset.py:236`, before and independently of that selection. The unselected 85% get
label 0 and `ignore_index=0` drops them from the loss. So GROVER is a precedent for the
functional-group target and not a precedent for hiding anything.

**GROVER is the only one of the six with warmup or a learning-rate schedule.**

### 6.3 GraphMVP — `chao1224/GraphMVP`, commit `80c42af`

The 3D-against-2D parallel. Pretraining entry point
`src_classification/pretrain_GraphMVP.py`; the regression submit script runs the same file.

One row is one setting. The unit differs by row and is named in the value.

| setting | value | file and line |
|---|---|---|
| projection head before the contrastive loss | none | `pretrain_GraphMVP.py:62-69`, `:124` |
| contrastive loss, as the published command runs it | `BCEWithLogitsLoss`, 1 negative per molecule | `util.py:43-54`, `submit_pre_training_GraphMVP.sh:24` |
| the other contrastive form in the code | `CrossEntropyLoss` over the batch-by-batch dot product | `util.py:32-41` |
| temperature | 0.1 | `src_classification/config.py:53` |
| generative block, one per direction | 300 features to 300 linear, BatchNorm, ReLU, 300 to 300 | `models/auto_encoder.py:31-36` |
| generative loss | MSE, with the target detached | `auto_encoder.py:27`, `:40-43` |
| weight on the contrastive part | 1 | `config.py:71` |
| weight on the generative part | 0.1 and 1, swept | `config.py:72` |
| optimizer | Adam | `pretrain_GraphMVP.py:153` |
| weight decay | 0 | `config.py:21` |
| learning rate | 1e-3, with the 3D side scaled to 1e-4 | `config.py:19`, submit script line 13 |
| learning-rate schedule | none in the code | — |
| batch size | 256 molecules | `config.py:17` |
| epochs | 100 | `config.py:18` |
| fraction of the input hidden in the published command | 0 | submit script lines 18 and 48 |
| molecules | 50,000 at 5 conformers each, from GEOM | `README.md:77`, `:81` |

Three facts sit outside that table.

**The two views are two trained encoders, not two feature blocks.** The 2D view is a 5-layer graph network over four integer
features per atom and bond (`models/molecule_gnn_model.py:191`, `:234`). The 3D view is
SchNet over atom types and conformer coordinates (`models/schnet.py:21`, `:85-88`). Both
output 300 features.

**Hiding, when switched on, deletes whole atoms rather than replacing them.**
`datasets/molecule_3D_masking_dataset.py:24-57` grows a connected subgraph of the kept atoms
and rewrites the graph, so the removed atoms are gone from both views. Atom-type masking
with an actual replacement value exists only in `pretrain_GraphMVP_hybrid.py`, at fraction
0.15, where the replacement is atom-type index 119 (`util.py:396`, `:409`, `config.py:34`).

**The checkpoint holds the 2D encoder only.** `pretrain_GraphMVP.py:23` saves
`molecule_model_2D.state_dict()`; the 3D encoder and both generative blocks go to a separate
file at lines 24-30. So whatever the 3D side learns is discarded before any downstream use.

**This parallel needs a layer the published code does not have.** The contrastive loss is a
dot product, `torch.mm(X, Y.transpose(1, 0))` at `util.py:35`, which is only defined when
both sides have the same number of features. GraphMVP's two views are both 300 features
wide because it trains two encoders that each output 300 (`config.py:26`). A hybrid's two
blocks come out at whatever width their representations already have, and nothing trains
them. Measured 2026-12-10 from `~/.cache/kirby/rep_cache/logd`: `pharmacophore3d` is 49
features and `usrcat` is 60, so a 3D block of both is 109; `ecfp4` plus `pdv` is 2,248.
So the published setup and a hybrid differ in two ways, not one: the widths are unequal, and
there is no encoder on either side to make them equal.

**OPEN, not decided.** Three candidate shared widths. 300 is GraphMVP's own. 109 is the
narrower block's own, and it adds no features. The third is no layer at all, in which case
the dot product is undefined and the sub-scenario cannot run as published. The first two
each add two layers that pretrain and are then discarded.

### 6.4 MoLFormer — `IBM/molformer`, commit `3b9ac43`

The hidden-features parallel. Pretraining path `training/run_pubchem_light.sh` to
`training/train_pubchem_light.py` to `training/pubchem_encoder.py`.

One row is one setting. The unit differs by row and is named in the value.

| setting | value | file and line |
|---|---|---|
| fraction of positions selected | 0.15, Bernoulli per position, special tokens excluded | `training/pubchem_encoder.py:15`, `:155-167` |
| of those selected, replaced by the mask token | 0.8 | `pubchem_encoder.py:170-172` |
| of those selected, replaced by a random token | 0.1 | `pubchem_encoder.py:174-177` |
| of those selected, left unchanged | 0.1 | `pubchem_encoder.py:179` |
| the mask token | `<mask>`, id 3, a learned row of the input embedding matrix | `pubchem_encoder.py:47`, `:50`, `train_pubchem_light.py:57` |
| which positions are scored | only the selected ones, by `ignore_index=-100` | `pubchem_encoder.py:168`, `train_pubchem_light.py:186` |
| loss | cross entropy, no reduction argument passed | `train_pubchem_light.py:186` |
| head | 768 features to 768 linear, gelu, LayerNorm, 768 to vocabulary linear with no bias | `train_pubchem_light.py:70-81` |
| weight tying between head and embedding | none | `train_pubchem_light.py:70-81` |
| optimizer | Apex `FusedLAMB`, betas 0.9 and 0.99 | `train_pubchem_light.py:152-158` |
| weight decay | 0.0 | `train_pubchem_light.py:153-154` |
| learning rate | 2.4e-4, as 3e-5 times a multiplier of 8 | `training/run_pubchem_light.sh:9-10` |
| warmup | none in the code | — |
| learning-rate schedule | none in the code | — |
| batch size | 1,200 molecules per process, no accumulation | `run_pubchem_light.sh:3`, `:19` |
| epochs | 4 | `run_pubchem_light.sh:12` |
| encoder | 12 layers, 768 features wide, 12 heads, maximum length 202 tokens | `run_pubchem_light.sh:4-7` |
| molecules | not stated in the code | — |

Two facts sit outside that table.

**This supplies the number that was open inside the hidden-features sub-scenario: 0.15.**

**The three-way split does not carry over unchanged, and this is a choice she has to make.**
MoLFormer's 0.1 random token and 0.1 unchanged exist because its network is not told where
the holes are — it has to infer that from the input. Her decided input tells it exactly
where the holes are, through the 0/1 flag beside each feature. So the reason for the split
is absent. **OPEN, not decided.** Two candidate treatments. The first sets every selected feature to 0
with its flag on, which is what her 0-plus-flag decision of 2026-12-09 already implies. The
second sets 0.8 of them to 0, gives 0.1 another molecule's value for that feature, and
leaves 0.1 real, with the flag on for all three.

### 6.5 ChemBERT ChEMBL — `jonghyunlee/ChemBERT_ChEMBL_pretrained`, no training code exists

**No training repository or script exists for this checkpoint.** The Hugging Face repository
holds seven files and none of them is code: `.gitattributes`, `README.md`, `config.json`,
`pytorch_model.bin`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`.
Its eight commits are an initial commit, a model upload, a tokenizer upload and five README
edits. The model card credits a paper by a different group and states the original was
trained with *"custom code"* that it does not link. The author's GitHub account has 36
repositories and none is a ChEMBL pretraining script. The one pretraining notebook the
author published trains a different checkpoint, `DrugLikeMoleculeBERT`, whose
`config.json` values differ from this one's.

What the card and the config do state:

One row is one setting. Eight of the thirteen have no source at all, because no training
code exists.

| setting | value | source |
|---|---|---|
| objective | not stated | — |
| masking fraction | not stated | — |
| the mask token | `[MASK]`, id 4 | `tokenizer.json`, `special_tokens_map.json` |
| loss | not stated | — |
| optimizer | AdamW | `README.md:32` |
| learning rate | 1e-4 | `README.md:33` |
| learning-rate schedule | none, stated as *"Learning rate scheduler: False"* | `README.md:34` |
| warmup | not stated | — |
| batch size | not stated | — |
| epochs | 50 | `README.md:35` |
| encoder | 8 layers, 256 features wide, 8 heads, intermediate 1024 | `config.json` |
| tokenizer | `PreTrainedTokenizerFast` over a `WordLevel` model, 70 entries, atom-level SMILES regex split | `tokenizer.json` |
| molecules | not stated; ChEMBL v33 is named | `README.md:40-41` |

The fact that decides what to do with this parallel is the first paragraph of this
subsection, not any cell. There is no training code. So eight of its thirteen settings
cannot be recovered from the source at all.

**OPEN, not decided.** Two candidate places for this parallel. It copies MoLFormer's
masking settings and is recorded as having done so. Or it stays a representation already in
the cache (256 features, `~/.cache/kirby/rep_cache/<ds>/chembert.npy`) and is not a
pretraining parallel. Nothing is cut either way, because its objective is the same
hidden-features objective MoLFormer already covers.

### 6.6 SELFormer — `HUBioDataLab/SELFormer`, main, tree `4969ca1`

One row is one setting. The unit differs by row and is named in the value.

| setting | value | file and line |
|---|---|---|
| fraction of positions selected | 0.15 | `roberta_model.py:60` |
| the mask token | `<mask>`, id 4 | `bpe_tokenizer.py:22`, `data/RobertaFastTokenizer/vocab.json` |
| learning rate | 5e-5 in all three shipped sets | `data/pretraining_hyperparameters.yml:7,20,33` |
| weight decay | 0.01 in all three sets | `pretraining_hyperparameters.yml:8,21,34` |
| optimizer | not stated in the code | — |
| warmup | not stated in the code | — |
| learning-rate schedule | not stated in the code | — |
| batch size | 16 molecules per device | `pretraining_hyperparameters.yml:4,17,30` |
| device count and accumulation | not stated in the code | — |
| epochs | 100 | `pretraining_hyperparameters.yml:6,19,32` |
| tokenizer | byte-pair encoding trained in the repository, split on SELFIES square brackets which are then deleted | `bpe_tokenizer.py:16-23` |
| molecules | not stated in the code; the example command subsets to 100,000 | `prepare_pretraining_data.py:20` |

One row is one of the three encoder sizes shipped in `data/pretraining_hyperparameters.yml`.
Every one of the three is 768 features wide.

| set | layers | attention heads |
|---|---|---|
| `my_set0`, line 2 | 8 | 12 |
| `my_set1`, line 15 | 6 | 6 |
| `my_set2`, line 28 | 12 | 4 |

Four facts sit outside those two tables.

**The repository does not record which of the three sets produced the released model.** The
pretraining script runs all three in turn (`train_pretraining_model.py`, the loop over
`hyperparameters.keys()`).

**The masking split, the scored positions and the loss are not in this repository at all.**
They are inside `transformers` 4.26.1, pinned at `data/requirements.yml:10`. That collator
replaces 0.8 of the selected tokens with the mask token, replaces 0.1 with a random token,
and leaves 0.1 unchanged. It sets every unselected position to `-100`, and
`RobertaForMaskedLM` computes a mean cross entropy over the rest.

**SELFormer holds out 20% of its molecules with a random split**,
`train_test_split(df, test_size=0.2, random_state=42)` at `roberta_model.py:56`, which the
standing rule in this repository forbids.

**The intermediate width is not stated anywhere.** `RobertaConfig` is built at
`roberta_model.py:46` without `intermediate_size`, and no such key appears in the shipped
hyperparameter file.

**SELFormer writes no masking code of its own.** Its whole contribution is
`mlm_probability=0.15` on one line, so SELFormer and ChemBERTa share one masking
implementation, Hugging Face's.

### 6.7 Target leakage, measured 2026-12-10

**GROVER's 85 functional groups and `pdv`'s 85 `fr_` features are the same 85 names.**
Measured by comparing GROVER's `RDKIT_PROPS` list (`grover/data/task_labels.py:17-33`)
against the names in `DEFAULT_DESCRIPTOR_LIST` (`src/kirby/representations/molecular.py`)
that begin `fr_`. Both sets hold 85 names. The two sets are equal, and neither has a name
the other lacks. So the leakage is exact, not approximate. If `pdv` is in the input, the
GROVER parallel's answer is in its input.

**mordred carries none of those 85 names.** `create_mordred`
(`src/kirby/representations/molecular.py:1076`) computes 1,613 descriptors and not one of
their names begins `fr_`. 55 of `pdv`'s 200 names also appear in mordred under the same
name, all of them VSA, EState and topological descriptors. So mordred does not have to come
out of the input for the GROVER parallel on name-identical grounds. **Not measured:**
whether some mordred descriptor is a near-duplicate *by value* of a functional group count.
mordred has its own acid, base and ring counts under different names.

**Defect in a docstring of this repository.** `src/kirby/representations/molecular.py:1079`
describes mordred as a *"Superset of RDKit PDV (200D)"*. By name it is not: 55 of `pdv`'s
200 names are in mordred and the 85 `fr_` names are not. Not edited.

**`pdv` is in use.** `FRAMEWORK_TASKS` at `tests/experiments/_shared.py:4204` holds 11
datasets. `pdv` is among logd's 12 representations (line 4208) and herg_ki's 11 (line 4212),
and buchwald_hartwig carries `reactant_pdv`, `product_pdv` and `concat_pdv` (lines
4262-4265). The ten-representation logd list seen earlier is the complexity grid, a
different list.

### 6.8 The fraction hidden — candidate values, no number separating them

One row is a candidate fraction. The column is how many features of a 2,000-feature
blueprint that fraction hides.

| fraction hidden | features hidden per molecule |
|---|---|
| 0.15 | 300 |
| 0.30 | 600 |

0.15 is published four times over: MoLFormer (`pubchem_encoder.py:15`), SELFormer
(`roberta_model.py:60`), GROVER's label selection (`groverdataset.py:186`) and GraphMVP's
atom masking (`config.py:34`). 0.30 appears once, in GraphMVP's own swept list before it was
overridden to 0 (`submit_pre_training_GraphMVP.sh:18`).

**No measured number separates the two.** All four sources chose 0.15 and none of them
reports trying another value, so this read names the candidates and cannot rank them.
Ranking needs a run at both values.

One fact outside the table decides how such a run has to be read. A SMILES token is one
character and a feature here is one descriptor. 300 hidden descriptors out of 2,000 removes
far more of what a molecule's input says about it than 15% of a string's characters does.
Descriptors are heavily correlated with each other.

### 6.9 What the six reads settled across all of them

Three of the six name an optimizer in their code: GROVER (Adam, `grover/util/utils.py:579`),
GraphMVP (Adam, `pretrain_GraphMVP.py:153`) and MoLFormer (Apex `FusedLAMB`,
`train_pubchem_light.py:158`). ChemBERTa, SELFormer and the ChemBERT checkpoint state none,
leaving Hugging Face's `Trainer` default.

**Only GROVER has warmup or a learning-rate schedule** (`grover/util/scheduler.py:67-95`).
The other five change the learning rate not at all during pretraining.

Learning rates span 5e-5 (ChemBERTa, SELFormer) to 1e-3 (GraphMVP). Batch sizes span 16
(SELFormer) to 1,200 (MoLFormer). Epochs span 3 in GROVER's published command to 100
(ChemBERTa, GraphMVP, SELFormer).

Every one of the six leaves at least two of the eight settings of §5.3 item 5 unstated in
its code. So no parallel can be specified end to end by copying its source alone, and every
parallel will carry at least two settings she has to write a value into.

---

## 7. This repository's own code, read 2026-12-10

This closes §5.5 and fills items 6, 7 and 10 of §5.3. Every line below was opened on
2026-12-10. Item 11, cost in hours, is **not** filled: no cost measurement for any
pretraining condition exists and none was taken.

### 7.1 What the one existing pretraining script writes

`src/kirby/models/pretrain_chembl_dnn.py` lines 218-236 save a dict with eleven keys:
`state_dict`, `input_dim`, `hidden_sizes`, `n_compounds`, `holdout_mse`, `holdout_rmse`,
`y_mean`, `y_std`, `rep_name`, `feat_mean`, `feat_scale`.

**The per-feature identity list is not among them.** §5.3 item 6 records that the identity
list has to travel beside the `state_dict`. What travels instead is `rep_name`, one string
naming one representation. A hybrid's input is features drawn from several representations
by index (`src/kirby/hybrid.py:920-930`). No key in that checkpoint can say which indices of
which representations produced the width it was trained at. So a checkpoint
pretrained on a hybrid would record its width and not its contents.

**The script accepts six representations and none of them is a hybrid.** `rep_funcs` at
lines 76-82 is `ecfp4`, `maccs`, `avalon`, `pdv`, `mordred`, `mol2vec`. A hybrid, and every
pretrained-encoder representation such as `molformer` or `graphmvp`, raises the unknown-rep
error at lines 85-87.

**Its objective is one `nn.MSELoss()` on `pActivity`** (line 142), with the target z-scored
by `y_mean` and `y_std` (lines 120-122). That is sub-scenario 1 of the five and the only one
the code can run today.

**It scales features with a plain `StandardScaler`** (lines 114-116), not this repository's
`FeatureScaler`. See 7.4.

### 7.2 How weights reach a downstream model

`src/kirby/models/dnn_pretrained.py`, class `PretrainedDNNRegressor`.

One row is one setting of `PretrainedDNNRegressor`. The unit differs by row and is named in
the value.

| setting | value | line |
|---|---|---|
| network | `Linear`, `ReLU`, `Dropout` per hidden size, then `Linear` to 1 | 61-70 |
| default hidden sizes | 256, 128, 64 features | 47 |
| dropout | 0.2 | 48 |
| what is loaded from the checkpoint | the whole `state_dict`, output layer included | 91-94 |
| `freeze_layers=0`, the default | full fine-tuning | 135-136 |
| `freeze_layers=-1` | every hidden layer frozen, only the output layer trains | 142-144 |
| `zero_shot=True` | no training at all | 99-131 |
| fine-tuning learning rate | 1e-4 | 49 |
| optimizer | Adam | 248 |
| learning-rate schedule | `ReduceLROnPlateau`, patience 5, factor 0.5 | 249-251 |
| loss | `nn.MSELoss()` | 252 |
| epochs | 200 | 50 |
| batch size | 256 molecules | 50 |
| early-stopping patience | 20 | 51 |
| early-stopping split | 80/20 | 213-233 |

Two facts sit outside that table.

**A width mismatch is a hard error, not a warning.** Lines 85-89 raise `ValueError` when the
checkpoint's saved `input_dim` differs from the number of features in the data. That is the
line that forces one blueprint for pretraining and every downstream use.

**The early-stopping split is group-aware only when `groups` is passed.** Lines 213-233 use
`GroupShuffleSplit` when it is, and a random permutation with a one-time warning when it is
not.

**The pretraining scaler is preferred over refitting.** Lines 174-196 load `feat_mean` and
`feat_scale` off the checkpoint and transform the downstream features with them. When the
checkpoint predates those two keys, those lines fall back to a fresh `StandardScaler` and
print a warning.

### 7.3 Masking a feature matrix does not exist anywhere in `src/kirby/`

Searched 2026-12-10 for `mask_ratio`, `mask_rate`, `mlm`, `random_mask`, `mask_frac`,
`masked_indices` and `def mask` across `src/kirby/`, excluding `FeatureScaler`'s
`binary_mask_`. Three hits, none of them a feature matrix:

- `src/kirby/finetuning/cgr_smiles_pretrain.py:253-345`, `pretrain_mlm`, hides tokens of a
  **string** with Hugging Face's `DataCollatorForLanguageModeling` at
  `mlm_probability=0.15` (line 261), continuing `DeepChem/ChemBERTa-77M-MLM`.
- `src/kirby/representations/forward_compat_omics.py:1091`, `:1105`, deliberately sets
  `config['mask_ratio'] = 0.0` so the encoding is frozen rather than a masked view.
- `src/kirby/representations/protein.py:2795`, a model name containing "mlm".

**So sub-scenario 5 extends nothing. It is new code either way.** The one precedent inside
this repository is `cgr_smiles_pretrain.py:261`, which already chose 0.15 — the same value
the four published sources chose (§6.8).

### 7.4 Two things that disagree: the scratch comparator is scaled and the transfer model is not, or the reverse

`src/kirby/models/dnn.py`, class `DNNRegressor`, **never scales features**. Its `fit` at
line 124 takes `X` as given; the only normalization it does is of the target, lines 140-146.
Searched the whole file for a scaler: none.

`src/kirby/models/dnn_pretrained.py`, class `PretrainedDNNRegressor`, **always scales
features inside `fit`**, lines 174-196.

In the hybrid search the caller scales first — `hybrid.py` uses `FeatureScaler` at lines
410, 1331, 2779 and about twenty other places, which leaves 0/1 features alone
(`src/kirby/scaling.py:39-70`). So `DNNRegressor` sees scaled features there.

In the existing model-transfer experiment the caller does not scale.
`tests/experiments/pretrain_rep/pretrain_rep_model_transfer.py` lines 275-276 build both
models' input with `apply_feature_selection`, which selects by index and `hstack`s
(`hybrid.py:5786`) and applies no scaler. Lines 280-283 then fit the transfer model, which
scales inside `fit`, and lines 291-292 fit the scratch model, which does not.

**So in that experiment the transfer network and the scratch network differ in two ways, not
one.** They differ in whether the weights were carried over. They also differ in whether the
features were scaled at all.
The comment at `dnn_pretrained.py:168-174` states the intent was the opposite — *"so binary
reps are not silently treated differently from DNN-scratch — both should see consistent
inputs"*.

Not checked: whether any of the other callers of `PretrainedDNNRegressor`
(`tests/experiments/imrie_transfer_learning.py`,
`tests/experiments/cross_species/same_target_transfer.py`,
`tests/experiments/cross_species/rodent_to_vet.py`,
`src/kirby/models/species_token_dnn.py`) scale before calling. No verdict is recorded here
about whether any published result is affected.

**A second disagreement, in the scaler itself.** `pretrain_chembl_dnn.py:115` uses
`StandardScaler`, which z-scores every feature. `hybrid.py` uses `FeatureScaler`, which
leaves 0/1 features at their own values by setting their mean to 0 and their spread to 1
(`src/kirby/scaling.py:62-70`). So a checkpoint's saved `feat_mean` and `feat_scale` carry
z-scoring of the 0/1 features of `ecfp4`, `maccs` and `avalon`, and a hybrid built through
`hybrid.py` does not. Both routes exist in the code today.

### 7.5 Leakage control

`src/kirby/datasets/pretrain_corpora.py:174-226`, `compose(name, exclude_inchikeys=...)`,
forwards the excluded set to each per-species ChEMBL fetch and applies it again to Polaris
sources. `collect_vet_inchikeys` at line 230 is the companion that builds the set.
`pretrain_chembl_dnn.py:351` and `:361` already pass `exclude_inchikeys=exclude_keys`. So the
route exists and is wired; what each parallel excludes is still a choice per §5.3 item 10.

### 7.6 What the eleven-item specification of §5.3 still lacks

Written as prose, because none of what follows is a number of one unit.

**Target construction** is filled for all five candidate values of `pretraining_label` by
section 6 above.

**Input and how it is corrupted** is part filled. The value in a hidden feature's slot is 0
and a 0/1 flag per feature says whether it was hidden, both decided by her on 2026-12-09.
What fraction of a molecule's features are hidden is open, with candidate values 0.15 and
0.30 and no number separating them. How the selected features are treated is open, with the
two candidate treatments in section 6.4.

**Architecture** is filled: section 6 for each published side, section 7.2 for this
repository's side.

**Loss** is filled for all five by section 6.

**Optimizer, learning rate, schedule, batch size and epochs** cannot be filled by copying
any source. Every one of the six published implementations leaves at least two of those five
unstated in its own code. So each parallel carries at least two values she has to write.

**What the saved artifact holds** is a gap, not a setting. Section 7.1 records that no
per-feature identity list travels with a checkpoint today; `rep_name` is one string naming
one representation.

**How the weights reach a downstream model** is filled by section 7.2.

**The comparator** is still open item 17. Section 7.4 is a defect in the comparator that
already exists, not an answer to how one should be built.

**Folds, metric and split** are unchanged: scaffold-group-aware, 3 to 5 folds, no random
splitting.

**Leakage control** has its route wired already, section 7.5. What each parallel excludes is
open.

**Cost in hours** is not measured for any pretraining condition, and nothing in this
session measured one.

---

## 8. What it costs to build a hybrid's features, measured 2026-12-14

Every millisecond figure below was measured on this laptop on 2026-12-14. The molecules were
the first 200 of `~/.cache/kirby/chembl/chembl_raw_CHEMBL240_Ki.csv`, which are real ChEMBL
molecules. One core, with `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `torch.set_num_threads`
all set to 1. Model loading was timed separately and is not in the per-molecule figure. Seven
of the seventeen were measured on 2026-11-28 and are carried over from
`PRETRAINING_PLAN_2026-11-27.md:356-365`; the other ten were measured on 2026-12-14.

### 8.1 Milliseconds per molecule

One row is one representation. The number is milliseconds to build that representation for
one molecule, on one core.

| representation | ms per molecule |
|---|---|
| mordred | 2,547.00 |
| grover | 361.85 |
| selformer | 280.98 |
| smited | 133.18 |
| molformer | 43.28 |
| chembert | 37.02 |
| pdv | 15.72 |
| chemberta | 9.23 |
| mhg_gnn | 8.02 |
| graphmvp | 6.24 |
| graph_kernel | 5.61 |
| avalon | 2.33 |
| maccs | 2.23 |
| atom_pair | 1.70 |
| ecfp4 | 1.65 |
| top_torsion | 1.58 |
| mol2vec | 1.47 |

Four representations are expensive and the rest are not. mordred, grover, selformer and
smited are the four. Three of those four are in most of the eleven datasets' lists: mordred in
9 of 11, grover in 9 of 11, smited in 10 of 11. selformer is in 1 of 11, qm9's.

### 8.2 Hours to build one dataset's whole list

One row is one dataset. The number is hours on one core to build every representation in that
dataset's `general` list for 3,000,000 molecules, which is the most `mammalian_chembl` can
return at `compose`'s default cap.

| dataset | hours on one core |
|---|---|
| adme_hlm | 2,630 |
| logd | 2,618 |
| adme_rlm | 2,600 |
| chembl_qsar_d2 | 2,600 |
| chembl_qsar_fxa | 2,600 |
| chembl_qsar_mpro | 2,600 |
| herg_ki | 2,595 |
| adme_mdr1 | 2,566 |
| qm9 | 2,552 |
| caco2 | 479 |

caco2 is the one cheap dataset, and the reason is that caco2's list has no mordred in it. With
mordred left out of the other nine they fall to between 429 and 507 hours. With mordred,
grover, selformer and smited all left out they fall to between 31 and 95 hours.

`herg_ic50` has no `DATASET_REPS` entry, so it has no list and no row above.

### 8.3 Two findings from the same run

**`create_grover` cannot find the GROVER repository on this laptop.** It searches
`/Users/apunt/kirby_models/grover`, `/Users/apunt/repos/grover`, `/Users/apunt/grover` and
`../grover`, and raises `FileNotFoundError`. The repository is on Seagate at
`/Volumes/seagate/kirby_models/grover`, with `grover_large.pt` beside it. The 361.85 ms figure
was taken by passing that path as `grover_dir` and `checkpoint_path`.

**`graph_kernel` returned 546 features on these 200 molecules**, after its own filter removed
4,709 of 5,255 for sparsity above 95%. That is the discovered feature space measured directly.
On a different set of molecules it returns a different width, which is why
`PRETRAINING_PLAN_2026-11-27.md:348-351` keeps it out of any carried-over hybrid.
