#!/usr/bin/env python3
"""The four ways of building an is-this-a-cliff classifier, as she defined them.

HER INSTRUCTION, 2026-11-28: "so I'm exploring different ways to have a AC or not
classifier. I can haveg multiple, that's totally fine, but I need them clearly defined", then
"lets test these ... try differnet models (ideally using the onfiugrations mentioned in
papers), use the respective datasets. This is its own sweep."

THE FOUR. Each one is a different answer to "what is the classifier handed", and each is
scored on the same held-out pairs so the four numbers can be read against each other. Sources
for every published detail are in PAPER_3_OUTLINE.md, section "What the literature gets on
cliff classification", whose numbers and quotes were checked against the papers themselves on
2026-12-16. The older write-up, thesis_provenance/LITERATURE_SEARCH_TBD7_2026-11-28.md, was
written from abstracts and has four wrong claims flagged at its top.

  per_molecule   one molecule's representation vector in, and the prediction is whether that
                 molecule carries MoleculeACE's own `cliff_mol` flag. This is the definition
                 moleculeace_cliff_model.py already ran. It is here as the comparison, scored
                 on molecules rather than pairs, and no published work uses it.

  mmp_kernel     a support vector machine on the matched molecular pair kernel. The published
                 kernel multiplies a Tanimoto kernel on the pair's shared core by a Tanimoto
                 kernel on the two substituents that differ (Molecules 26 (2021) 4916). Two
                 pairs each have two substituents and no source read says how to compare two
                 unordered sets of two, so the substituent half here is the average of the two
                 matchings, which keeps the kernel symmetric and independent of the order the
                 pair was stored in. The support vector machine runs without tuning.
                 This was the preferred method over 100 activity classes (Tamura, Miyao and
                 Bajorath 2023), "albeit by relatively small margins" over eight others, and a
                 message passing network on separate input graph components was slightly ahead
                 of it on balanced accuracy. Checked against the paper 2026-12-16.

  pair_vector    one vector built from both molecules, handed to any classifier in this
                 repository's own registry. Three constructions run, because the sources
                 disagree and one is already ruled out:
                   sum_absdiff   the elementwise sum and the elementwise absolute difference,
                                 concatenated. Independent of which molecule is stored first.
                   concat        the two vectors end to end, ordered by canonical SMILES so
                                 the order carries no information about potency.
                   absdiff       the absolute difference alone. CORRECTED 2026-12-16: an
                                 earlier version of this docstring said Dablander et al. call
                                 the plain difference "consistently inferior to ECFPs and
                                 GINs", so that this construction had a published result
                                 against it. That quote is not in their paper, and their paper
                                 builds no difference between two molecules' vectors at all:
                                 it predicts each molecule's activity separately and
                                 thresholds the difference of the two predictions. So no
                                 published result stands against this construction, and it
                                 runs as a candidate like the other two.

  twin           both molecules through the same small network with shared weights, the two
                 outputs combined by their absolute difference and their product, and a head
                 trained on the pair label with binary cross-entropy. CORRECTED 2026-12-16:
                 an earlier version of this docstring called this the architecture of the 2024
                 ICML workshop paper (Valdez Cordova, LXAI at ICML 2024). It is not. There the
                 weight-shared twin network is a pre-training step, its two outputs are joined
                 by a Manhattan or cosine distance rather than by an absolute difference and a
                 product, and every number that paper reports comes from a separate classifier
                 taking one molecule's 2048-bit ECFP through the frozen encoder. The twin here
                 is this repository's own, trained end to end on the pair label.

WHAT IS SCORED. Matthews correlation and balanced accuracy, two of the four Tamura, Miyao and
Bajorath report (the others are recall and precision), plus AUROC. Accuracy is not reported: the share of cliff pairs on one
MoleculeACE target ran from 2.2 to 17.7 per cent in the 2026-11-28 crash check, and accuracy
tracks that share.
"""
from __future__ import annotations

import operator
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for _p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

#: How a pair becomes one vector. `absdiff` is the one with a published result against it.
PAIR_INPUTS = ('sum_absdiff', 'concat', 'absdiff')

#: The classifiers run on a pair vector. Every name is in this repository's own registry
#: (kirby.find_best_hybrid.DEFAULT_MODELS), and the list covers the families Tamura, Miyao and
#: Bajorath compared: a nearest-neighbour classifier, tree ensembles, a kernel method and a
#: neural network.
PAIR_VECTOR_MODELS = ('knn', 'rf', 'lightgbm', 'xgboost', 'svm', 'dnn')

#: Bits in the Morgan fingerprint of a core or a substituent fragment.
FRAGMENT_BITS = 2048

#: Radius of that fingerprint. 2 is ECFP4, which is what every source read uses.
FRAGMENT_RADIUS = 2


# ---------------------------------------------------------------------------
# Fragment fingerprints and the matched molecular pair kernel
# ---------------------------------------------------------------------------

def fragment_fingerprints(fragment_smiles):
    """One Morgan fingerprint per fragment SMILES, as a 0/1 array.

    A fragment carries a dummy atom from the cut, which RDKit parses, so the fingerprint is
    taken on the fragment as written.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=FRAGMENT_RADIUS, fpSize=FRAGMENT_BITS)
    cache, out = {}, np.zeros((len(fragment_smiles), FRAGMENT_BITS),
                              dtype=np.float32)
    for row, smi in enumerate(fragment_smiles):
        if smi in cache:
            out[row] = cache[smi]
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or not mol.GetNumAtoms():
                raise ValueError('Invalid fragment SMILES')
            arr = np.asarray(gen.GetFingerprintAsNumPy(mol))
            if arr.shape != (FRAGMENT_BITS,) or not np.all((arr == 0) | (arr == 1)):
                raise ValueError(f'Expected a fingerprint with {FRAGMENT_BITS} binary entries')
            vec = np.asarray(arr, dtype=np.float32)
        except Exception as exc:
            raise ValueError(f'Fingerprint failed at fragment index {row}. {exc}') from exc
        cache[smi] = vec
        out[row] = vec
    return out


def tanimoto_kernel(left, right):
    """Tanimoto similarity between every row of `left` and every row of `right`.

    Both are 0/1 arrays with the same number of features. A row of all zeros has similarity 0
    to everything, including itself, because the Tanimoto of two empty sets is undefined.
    """
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    shared = left @ right.T
    left_on = left.sum(axis=1)[:, None]
    right_on = right.sum(axis=1)[None, :]
    union = left_on + right_on - shared
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.where(union > 0, shared / np.maximum(union, 1e-12), 0.0)
    return out.astype(np.float64)


# Only the working memory depends on the tile size. Every pair is retained.
_MMP_TILE_SIZE = 512


def mmp_training_matrix_bytes(n_pairs):
    """Bytes for the dense training kernel alone, excluding fingerprints and SVC."""
    n_pairs = operator.index(n_pairs)
    if n_pairs < 0:
        raise ValueError('The training pair count cannot be negative')
    return n_pairs * n_pairs * np.dtype(np.float64).itemsize


def check_mmp_memory(n_pairs):
    """Refuse a fit whose training matrix alone exceeds the allocation."""
    from experiments.orchestrate.ledger import this_mem_gb

    allocated = this_mem_gb()
    required = mmp_training_matrix_bytes(n_pairs) / 2**30
    if allocated and required >= allocated:
        raise MemoryError(f'{n_pairs} training pairs require {required:.2f} GiB for the '
                          f'training matrix alone. Allocation {allocated:g} GiB.')


def _pair_count(core, sub_i, sub_j):
    if not len(core) == len(sub_i) == len(sub_j):
        raise ValueError('Each pair needs a core and both substituents')
    return len(core)


def _mmp_slices(size):
    if size == 0:
        # Preserve the kernel and SVC checks on empty inputs.
        yield slice(0, 0)
    for start in range(0, size, _MMP_TILE_SIZE):
        yield slice(start, start + _MMP_TILE_SIZE)


def _mmp_tile(core_a, sub_i_a, sub_j_a, core_b, sub_i_b, sub_j_b):
    core = tanimoto_kernel(core_a, core_b)
    straight = tanimoto_kernel(sub_i_a, sub_i_b) * tanimoto_kernel(sub_j_a, sub_j_b)
    crossed = tanimoto_kernel(sub_i_a, sub_j_b) * tanimoto_kernel(sub_j_a, sub_i_b)
    return core * 0.5 * (straight + crossed)


def mmp_kernel(core_a, sub_i_a, sub_j_a, core_b, sub_i_b, sub_j_b):
    """The matched molecular pair kernel between two sets of pairs.

    The published kernel is a product of a Tanimoto kernel on the core and a Tanimoto kernel
    on the substituents. The substituent half here averages the two ways of matching one
    pair's two substituents to the other pair's, so the value does not depend on which
    molecule of a pair was stored first.
    """
    n_a = _pair_count(core_a, sub_i_a, sub_j_a)
    n_b = _pair_count(core_b, sub_i_b, sub_j_b)
    kernel = np.empty((n_a, n_b), dtype=np.float64)
    for a in _mmp_slices(n_a):
        for b in _mmp_slices(n_b):
            kernel[a, b] = _mmp_tile(core_a[a], sub_i_a[a], sub_j_a[a],
                                     core_b[b], sub_i_b[b], sub_j_b[b])
    return kernel


# ---------------------------------------------------------------------------
# The pair vector
# ---------------------------------------------------------------------------

def pair_vectors(X, pairs, how, order_key=None):
    """One vector per pair, built from the two molecules' representation vectors.

    Args:
        X: one representation vector per molecule.
        pairs: the dict build_pairs returned.
        how: one of PAIR_INPUTS.
        order_key: a sortable value per molecule used to put the two molecules of a pair in a
            fixed order for `concat`. Canonical SMILES is what the sweep passes. Without it,
            `concat` would encode the dataset's own molecule order.
    """
    if how not in PAIR_INPUTS:
        raise ValueError(f'no such pair input {how!r}; they are {PAIR_INPUTS}')
    X = np.asarray(X, dtype=np.float32)
    i, j = pairs['i'], pairs['j']
    if how == 'sum_absdiff':
        return np.hstack([X[i] + X[j], np.abs(X[i] - X[j])])
    if how == 'absdiff':
        return np.abs(X[i] - X[j])
    if order_key is None:
        raise ValueError("'concat' needs order_key, or the dataset's own "
                         'molecule order would become a feature')
    key = np.asarray(order_key, dtype=object)
    first_is_i = np.array([key[a] <= key[b] for a, b in zip(i, j)])
    left = np.where(first_is_i[:, None], X[i], X[j])
    right = np.where(first_is_i[:, None], X[j], X[i])
    return np.hstack([left, right])


# ---------------------------------------------------------------------------
# The three fitted classifiers
# ---------------------------------------------------------------------------

def fit_mmp_kernel_svm(train, test, y_train):
    """Untuned support vector machine on the matched molecular pair kernel."""
    from sklearn.svm import SVC

    y_train = np.asarray(y_train, dtype=int)
    check_mmp_memory(len(y_train))
    training = train['core'], train['sub_i'], train['sub_j']
    model = SVC(kernel='precomputed', class_weight='balanced')
    # SVC needs the full training matrix only during fit.
    model.fit(mmp_kernel(*training, *training), y_train)
    held_out = test['core'], test['sub_i'], test['sub_j']
    scores = []
    for section in _mmp_slices(_pair_count(*held_out)):
        part = (values[section] for values in held_out)
        # Keep only the scores even if a prediction is a view into the kernel.
        scores.append(model.decision_function(mmp_kernel(*part, *training)).copy())
    return np.concatenate(scores), model.C


def fit_pair_vector_model(name, X_train, y_train, X_test, n_samples=None):
    """One registry classifier on the pair vectors.

    Returns scores on the test pairs, higher meaning more cliff-like.
    """
    from experiments._shared import get_model_factories

    y_train = np.asarray(y_train, dtype=int)
    factories = get_model_factories(
        [name], 'classification',
        len(y_train) if n_samples is None else n_samples)
    factory = factories.get(name)
    if factory is None:
        raise RuntimeError(f'the registry has no classification factory for '
                           f'{name!r} at this size')
    model = factory()
    # The general registry can substitute a random forest when a package
    # is missing. A comparison has to report the model actually requested.
    if name == 'lightgbm':
        from lightgbm import LGBMClassifier
        if not isinstance(model, LGBMClassifier):
            raise RuntimeError('Expected the LightGBM classifier')
    elif name == 'xgboost':
        from xgboost import XGBClassifier
        if not isinstance(model, XGBClassifier):
            raise RuntimeError('Expected the XGBoost classifier')
    model.fit(X_train, y_train)
    if hasattr(model, 'predict_proba'):
        prob = np.asarray(model.predict_proba(X_test))
        if prob.ndim == 2 and prob.shape[1] == 2:
            return prob[:, 1]
        return prob.ravel()
    if hasattr(model, 'decision_function'):
        return np.asarray(model.decision_function(X_test)).ravel()
    return np.asarray(model.predict(X_test), dtype=float)


def fit_twin_network(X, pairs_train, y_train, pairs_test, hidden=256,
                     embedding=64, epochs=60, batch=128, lr=1e-3, seed=42):
    """A network that sees both molecules of a pair through shared weights.

    Both molecules pass through the same two-layer encoder. The two outputs are combined by
    their absolute difference and their elementwise product, which is symmetric in the two
    molecules, and a head returns one number per pair. Training is binary cross-entropy with
    the positive class weighted by how rare it is.

    Returns scores on the test pairs, higher meaning more cliff-like.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    device = 'cpu'
    X_t = torch.tensor(np.asarray(X, dtype=np.float32), device=device)
    y_t = torch.tensor(np.asarray(y_train, dtype=np.float32), device=device)
    i_tr = torch.tensor(np.asarray(pairs_train['i'], dtype=np.int64))
    j_tr = torch.tensor(np.asarray(pairs_train['j'], dtype=np.int64))
    i_te = torch.tensor(np.asarray(pairs_test['i'], dtype=np.int64))
    j_te = torch.tensor(np.asarray(pairs_test['j'], dtype=np.int64))

    encoder = nn.Sequential(
        nn.Linear(X_t.shape[1], hidden), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(hidden, embedding), nn.ReLU()).to(device)
    head = nn.Sequential(
        nn.Linear(2 * embedding, embedding), nn.ReLU(),
        nn.Linear(embedding, 1)).to(device)

    n_pos = float(y_t.sum().item())
    n_neg = float(len(y_t) - n_pos)
    pos_weight = torch.tensor([n_neg / n_pos if n_pos > 0 else 1.0],
                              device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=lr)

    def forward(i_idx, j_idx):
        left = encoder(X_t[i_idx])
        right = encoder(X_t[j_idx])
        return head(torch.cat([torch.abs(left - right), left * right],
                              dim=1)).squeeze(1)

    n = len(y_t)
    for _epoch in range(epochs):
        encoder.train(); head.train()
        order = torch.randperm(n)
        for start in range(0, n, batch):
            sel = order[start:start + batch]
            optimiser.zero_grad()
            loss = loss_fn(forward(i_tr[sel], j_tr[sel]), y_t[sel])
            loss.backward()
            optimiser.step()

    encoder.eval(); head.eval()
    with torch.no_grad():
        return forward(i_te, j_te).cpu().numpy()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def scores(y_true, y_score, threshold=0.0, positive_rate=None):
    """Matthews correlation, balanced accuracy and AUROC on one group of pairs.

    `threshold` turns a score into a prediction. A probability needs 0.5 and a decision
    function needs 0.0, so the caller passes the right one.
    """
    from sklearn.metrics import (balanced_accuracy_score, matthews_corrcoef,
                                 roc_auc_score)

    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    out = {'n_pairs': int(len(y_true)),
           'n_cliff_pairs': int(y_true.sum()),
           'share_cliff_pairs': (float(y_true.mean()) if len(y_true)
                                 else None)}
    if len(y_true) == 0:
        return {**out, 'matthews_correlation': None,
                'balanced_accuracy': None, 'auroc': None}
    pred = (y_score > threshold).astype(int)
    one_class = len(set(y_true.tolist())) < 2
    out['matthews_correlation'] = (None if one_class
                                   else float(matthews_corrcoef(y_true, pred)))
    out['balanced_accuracy'] = (None if one_class else
                                float(balanced_accuracy_score(y_true, pred)))
    out['auroc'] = None if one_class else float(roc_auc_score(y_true, y_score))
    if positive_rate is not None:
        out['predicted_cliff_share'] = float(pred.mean())
    return out
