#!/usr/bin/env python3
"""Pretraining on a hybrid input: one dataset, one outer fold, one result file.

    python tests/experiments/papers/pretraining.py DATASET --fold 2 \
        --objective rdkit_descriptors \
        --pretraining-molecules /path/to/molecules.smi \
        --fractions-hidden 0.15,0.30,0.60 --output <run>/pretraining

This is one unit of the `pretraining` step of the Papers 2 and 3 ledger
(tests/experiments/papers/plan.py). Adelaide named the step and the experiment
on 2026-12-16: *"i don't know what there is to name. maybe "pretraining"?"*.

WHAT ONE UNIT DOES, in order:

1.  Takes this fold's best-scoring blueprint from `search_reps_excluded`, the
    search with mordred, graph_kernel and dimenetpp left out of the candidate
    representations. The search is read from its stored file; none is run here.
2.  Applies that blueprint to this fold's TRAINING molecules with
    `kirby.find_best_hybrid.apply_blueprint`, which is what produces the stored
    feature choice: which feature of each representation the blueprint took
    (`kirby.stored_feature_choice`). The choice is written beside the result.
3.  Builds those same features on the pretraining molecules, through
    `kirby.hybrid.apply_feature_selection`. It raises rather than returning a
    narrower matrix when a representation is missing or an index is out of
    range.
4.  Pretrains a network on those features at each fraction of features hidden.
5.  Scores this fold's held-out molecules twice per fraction: once with the
    pretrained weights and no further training, once with those weights trained
    further on this fold's training molecules.

Her decisions of 2026-12-16, each implemented here and none re-opened:

  - One unit per outer fold. Each fold keeps its own blueprint, applies it to
    its own training molecules, pretrains on those features and is scored on
    its own held-out molecules. Nothing here chooses between the five folds.
  - The model is the DNN at its default settings, hidden sizes 256, 128, 64.
    No tabular transformer.
  - Both carried-weight scenarios run.
  - The descriptor target is RDKit's own full descriptor list minus `Ipc`,
    which is the procedure ChemBERTa's own code runs
    (`descriptor_list='rdkit_desclist_minus_ipc'`).
  - Descriptor targets are standardised over the training part only
    (`standardize='training_part_only'`), never over every molecule.
  - The hiding objective scores the hidden features only and uses one loss term
    for all features (`loss_over='hidden_entries_only'`,
    `binary_feature_handling='one_term_for_every_feature'`).
  - The fractions of features hidden are 0.15, 0.30 and 0.60.
  - The GraphMVP comparison is dropped entirely, so there is no objective that
    contrasts a 3D feature block against a 2D feature block, and this script
    takes no argument that would build one.

TRAINING SETTINGS. The pretraining runs the settings already in
`src/kirby/models/pretrain_chembl_dnn.py`: Adam, learning rate 1e-3, 200
epochs, batch 1024, early stopping at 30 epochs, ReduceLROnPlateau with
patience 10 and factor 0.5, gradient norm clipped at 1.0, and a 90/10 holdout
of the pretraining molecules for early stopping.

TWO ARGUMENTS ARE REQUIRED AND HAVE NO DEFAULT.

  --pretraining-molecules   the file of molecules the network pretrains on, one
      SMILES per line, in the file's own order. Which molecules those are is
      Adelaide's to name: the counts in her table (2,084,472 and 11,000,000)
      come from releases this repository does not download, and the file is
      written by `scripts/build_pretraining_molecule_list.py`, which also
      applies the exclusion list that keeps the molecules of her eleven
      datasets out. The order of the file is the order of the molecules,
      because every representation is cached under a hash of the joined list.
  --objective               what the network is trained to predict while it is
      pretrained. Four values, listed in OBJECTIVES below. GraphMVP is dropped,
      so there is no fifth.

SETTINGS WITH NO VALUE FROM HER, recorded in every result file this writes
under 'settings_with_no_value_from_her' and named here so nothing reads as
decided:

  - the loss for the three objectives that are not the hiding one. Mean squared
    error is used, which is the one loss already in the repository's pretraining
    (`pretrain_chembl_dnn.py:142`, `nn.MSELoss`). For the functional-group
    target, whose values are all 0 or 1, a cross-entropy term is the other
    candidate and she has written no value.
  - the training settings of the FURTHER training on her dataset. She wrote one
    set of training settings, the pretraining ones above, and they are used for
    both. `PretrainedDNNRegressor`'s own defaults (learning rate 1e-4, batch
    256, early stopping at 20) are a different set nobody chose for this.
  - whether the features are standardised before they are hidden. They are,
    with `kirby.scaling.FeatureScaler` fitted on the pretraining training part
    only, so a hidden slot holds exactly 0 on the scale the network sees and
    her dataset's features reach the carried weights on the scale those weights
    were trained on.

WHAT THE NO-FURTHER-TRAINING SCORE CAN AND CANNOT COVER. The carried output
layer predicts what the network was pretrained to predict. For
`chembl_activity` that is one measured activity per molecule, so the carried
network produces one number per molecule and is scored directly. For the other
three objectives the carried output layer produces 207 descriptor values, 85
functional-group values or one value per feature of the hybrid, and the
dataset's label is one number, so those outputs are not a prediction of her
label at all. That scenario is then recorded as not scored, with both widths
named, rather than being turned into a number by a rule nobody wrote.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np   # noqa: E402

SEED = 42
TIER = 'general'
RESULT_SCHEMA = 'pretraining_on_hybrid_input_2026_12_16'

#: What the network can be trained to predict while it is pretrained. One entry
#: per value `--objective` accepts; the text is what that value means.
OBJECTIVES = {
    'chembl_activity': 'a measured ChEMBL activity, one number per molecule',
    'rdkit_descriptors': "the descriptor block: RDKit's own descriptor list "
                         'minus Ipc, standardised over the training part only',
    'rdkit_functional_groups': 'which RDKit functional groups the molecule has, '
                               '0 or 1 per group',
    'hidden_features': 'the hidden features themselves, scored over the hidden '
                       'entries only, one loss term for all features',
}
#: Dropped entirely by Adelaide, 2026-12-16: "drop graphmvp". Named here only so
#: a reader of this file sees that the absent fifth value is a decision.
DROPPED_OBJECTIVE = ('a 3D feature block contrasted against a 2D feature block '
                     '(GraphMVP): dropped by Adelaide 2026-12-16')

# Her decisions of 2026-12-16 for the two target settings.
DESCRIPTOR_LIST = 'rdkit_desclist_minus_ipc'
DESCRIPTOR_STANDARDIZE = 'training_part_only'
# Her decision of 2026-12-16 for the hiding objective's loss.
HIDING_LOSS_OVER = 'hidden_entries_only'
HIDING_BINARY_HANDLING = 'one_term_for_every_feature'

# The training settings already in src/kirby/models/pretrain_chembl_dnn.py.
LEARNING_RATE = 0.001
EPOCHS = 200
BATCH_SIZE = 1024
EARLY_STOP_PATIENCE = 30
PLATEAU_PATIENCE = 10
PLATEAU_FACTOR = 0.5
GRAD_CLIP = 1.0
#: pretrain_chembl_dnn.py:124-127 holds out a tenth of the pretraining molecules
#: for early stopping.
PRETRAIN_HOLDOUT_SHARE = 0.1
#: The share of her fold's training molecules held out for early stopping while
#: the carried weights are trained further, group-aware when the dataset has
#: scaffold groups (dnn_pretrained.py:224-240).
FURTHER_HOLDOUT_SHARE = 0.2
#: build_net's dropout (pretrain_chembl_dnn.py:48) and DNNRegressor's default.
DROPOUT = 0.2
#: What `batch_loss` is called with for the further training on her dataset: one
#: number per molecule against her label, a mean squared error. It is not one of
#: the four pretraining objectives and never reaches a result file as one.
MEAN_SQUARED_ERROR = 'mean_squared_error'

#: The limitation every write-up of a ChemBERTa parallel has to carry
#: (PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md section 6), copied into
#: every result file written under the descriptor objective.
CHEMBERTA_LIMITATION = (
    'ChemBERTa was pretrained by its authors on 77,000,000 PubChem molecules. '
    'This objective runs its target, the RDKit descriptor list, on whatever '
    'molecule list this unit was given, which her table caps at 11,000,000. A '
    'ChemBERTa parallel that loses may be losing on the molecule count rather '
    'than on the objective, and this run cannot tell those two apart. Every '
    'figure caption, table and section reporting this number has to say so.')

SETTINGS_WITH_NO_VALUE_FROM_HER = {
    'loss_for_the_objectives_that_are_not_hiding': (
        'mean squared error is used, the one loss already in '
        'pretrain_chembl_dnn.py:142. For the functional-group target, whose '
        'values are all 0 or 1, a cross-entropy term is the other candidate.'),
    'training_settings_of_the_further_training': (
        'the pretraining settings above are used for both, because she wrote '
        'one set. PretrainedDNNRegressor defaults to learning rate 1e-4, batch '
        '256 and early stopping at 20, which is a different set.'),
    'standardising_the_features_before_they_are_hidden': (
        'the features are standardised with kirby.scaling.FeatureScaler fitted '
        'on the pretraining training part only, so a hidden slot holds exactly '
        '0 on the scale the network sees.'),
}


# ── The pretraining molecules ──────────────────────────────────────────────

def read_pretraining_molecules(path):
    """The SMILES of the molecule file, in the file's own order.

    `kirby.datasets.pretrain_corpora.read_molecule_list` does the reading, so
    this unit and the script that wrote the file agree on what the file is.
    Nothing is sorted or deduplicated: a representation is cached under a hash
    of the joined list, so a reordering rebuilds every representation.
    """
    from kirby.datasets.pretrain_corpora import read_molecule_list
    return read_molecule_list(path)


def read_activity_field(path, field='pActivity'):
    """The measured activity of each molecule in the file, or None.

    Only the `chembl_activity` objective needs one. The molecule list written by
    scripts/build_pretraining_molecule_list.py holds SMILES and nothing else, so
    this returns None for it and the caller stops with that said. A .csv or .tsv
    whose header names `pActivity` (the field name of
    `pretrain_corpora.CHEMBL_SCHEMA`) is read, one value per molecule, in the
    file's order; a line whose value is not a number makes the whole file
    unusable and raises, rather than dropping a molecule and misaligning the
    rest.
    """
    p = Path(path)
    sep = '\t' if p.suffix.lower() in ('.tsv', '.tab') else ','
    with p.open() as fh:
        header = fh.readline().strip()
        names = [c.strip().strip('"') for c in header.split(sep)]
        if field not in names:
            return None
        column = names.index(field)
        out = []
        for i, line in enumerate(fh, start=2):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            cells = line.split(sep)
            if len(cells) <= column:
                raise ValueError(
                    f'{p} line {i} has {len(cells)} fields, so it carries no '
                    f'{field!r}. Every molecule needs one, or the activities '
                    f'and the molecules no longer line up.')
            try:
                out.append(float(cells[column].strip().strip('"')))
            except ValueError:
                raise ValueError(
                    f'{p} line {i}: {cells[column]!r} in field {field!r} is not '
                    f'a number.')
    return np.asarray(out, dtype=np.float64)


# ── The network ────────────────────────────────────────────────────────────

def build_network(input_width, output_width, hidden_sizes):
    """The architecture of `pretrain_chembl_dnn.build_net`, with the output
    width as an argument.

    That function's output layer is one value wide, which fits a measured
    activity and none of the other three objectives: the descriptor block, the
    functional groups and the hidden features each need one output per target
    feature. Everything else -- Linear, ReLU, Dropout per hidden size, a Linear
    output -- is the same, with the same dropout of 0.2.
    """
    import torch.nn as nn
    layers = []
    prev = int(input_width)
    for h in hidden_sizes:
        layers += [nn.Linear(prev, int(h)), nn.ReLU(), nn.Dropout(DROPOUT)]
        prev = int(h)
    layers.append(nn.Linear(prev, int(output_width)))
    return nn.Sequential(*layers)


def batch_input(X, rows, fraction_hidden, rng):
    """One batch's input: its features hidden, then the flags.

    The hiding is drawn HERE, for this batch, and not once for every molecule.
    Two reasons, both measured.

    Memory. At 2,066,578 pretraining molecules and a 2,000-feature budget the
    hybrid alone is 15.4 GB in float32; hiding it whole and building the doubled
    input holds about 92 GB at once, against 15.6 MB for one batch of 1,024.

    What the objective is. Drawn once, the same features are hidden in every one
    of the 200 epochs, so the network can learn which they are and the other
    features are never a target. Every published version of this redraws:
    MoLFormer's collator draws per batch (`training/pubchem_encoder.py:155-167`).

    `fraction_hidden` of 0.0 hides nothing and every flag is 0, which is how her
    dataset's molecules are fed in when the network is scored.
    """
    from kirby.feature_hiding import hide_features, network_input
    block = np.ascontiguousarray(X[rows])
    hidden, flags, index = hide_features(block, rng,
                                         fraction_hidden=fraction_hidden)
    return network_input(hidden, flags), block, index


def batch_loss(net, objective, X, target, rows, fraction_hidden, rng):
    """One batch's loss, by the objective.

    `rows` is the positions of this batch. Under 'hidden_features' the loss
    scores the hidden entries only, with one loss term for all features, which
    is her decision of 2026-12-16.
    Under 'rdkit_functional_groups' the target is 0 or 1 per group, so the loss
    is binary cross entropy on the network's output read as a logit, which is
    what GROVER's own code uses for the same target
    (grover/model/models.py:219, BCEWithLogitsLoss(reduction="mean"), no
    positive-class weighting). Under every other value, including the further
    training on her dataset, the loss is a mean squared error against `target`
    and nothing is hidden.
    """
    import torch
    from kirby.feature_hiding import hidden_feature_loss

    X_in, block, index = batch_input(X, rows, fraction_hidden, rng)
    pred = net(torch.from_numpy(X_in))
    if objective == 'hidden_features':
        terms = hidden_feature_loss(
            pred, block, index,
            loss_over=HIDING_LOSS_OVER,
            binary_feature_handling=HIDING_BINARY_HANDLING)
        return terms['all_features'], int(terms['all_features_n'])
    y = torch.from_numpy(np.ascontiguousarray(target[rows]))
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if objective == 'rdkit_functional_groups':
        # The target is 0 or 1 per group; GROVER's own code scores it with
        # BCEWithLogitsLoss(reduction="mean") and no positive-class weighting
        # (grover/model/models.py:219).
        return (torch.nn.functional.binary_cross_entropy_with_logits(pred, y),
                int(y.numel()))
    return torch.nn.functional.mse_loss(pred, y), int(y.numel())


def train_network(net, objective, X, target, train_rows, holdout_rows, *,
                  fraction_hidden, log=print, epochs=EPOCHS,
                  learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
                  patience=EARLY_STOP_PATIENCE, label=''):
    """Train `net` with the settings of pretrain_chembl_dnn.py and return the
    best state by holdout loss, with the loss history.

    `X` is the plain feature matrix, not the doubled input: each batch's hiding
    and its flags are built inside the loop (`batch_input`), so the doubled input
    exists one batch at a time.

    The training batches redraw their hidden features every epoch, from a
    generator seeded by the epoch, so a rerun gives the same sequence. The
    holdout batches redraw from the same seed every epoch, so the holdout loss
    the early stopping compares is a loss on the same holes each time.
    """
    import torch

    torch.manual_seed(SEED)
    optimizer = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=PLATEAU_PATIENCE, factor=PLATEAU_FACTOR)

    best_loss, best_state, waited, ran = float('inf'), None, 0, 0
    history = []
    rng = np.random.RandomState(SEED)
    t0 = time.time()
    for epoch in range(int(epochs)):
        ran = epoch + 1
        net.train()
        order = train_rows[rng.permutation(len(train_rows))]
        hide_rng = np.random.default_rng(SEED + epoch)
        total, n_batches = 0.0, 0
        for start in range(0, len(order), int(batch_size)):
            rows = order[start:start + int(batch_size)]
            optimizer.zero_grad()
            loss, _n = batch_loss(net, objective, X, target, rows,
                                  fraction_hidden, hide_rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            optimizer.step()
            total += float(loss.item())
            n_batches += 1
        net.eval()
        with torch.no_grad():
            holdout_total, holdout_batches = 0.0, 0
            holdout_rng = np.random.default_rng(SEED)
            for start in range(0, len(holdout_rows), int(batch_size)):
                rows = holdout_rows[start:start + int(batch_size)]
                loss, _n = batch_loss(net, objective, X, target, rows,
                                      fraction_hidden, holdout_rng)
                holdout_total += float(loss.item())
                holdout_batches += 1
        holdout_loss = holdout_total / max(holdout_batches, 1)
        scheduler.step(holdout_loss)
        history.append({'epoch': ran,
                        'train_loss': total / max(n_batches, 1),
                        'holdout_loss': holdout_loss})
        if holdout_loss < best_loss:
            best_loss = holdout_loss
            best_state = {k: v.detach().cpu().clone()
                          for k, v in net.state_dict().items()}
            waited = 0
        else:
            waited += 1
        if ran == 1 or ran % 20 == 0:
            log(f'  {label}epoch {ran}: train {history[-1]["train_loss"]:.5f}, '
                f'holdout {holdout_loss:.5f}, waited {waited}/{patience}',
                flush=True)
        if waited >= int(patience):
            log(f'  {label}early stop at epoch {ran}', flush=True)
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return {'state_dict': best_state, 'best_holdout_loss': best_loss,
            'epochs_run': ran, 'history': history,
            'seconds': round(time.time() - t0, 1)}


def carry_weights(net, state_dict):
    """Load every parameter of `state_dict` whose name and shape `net` has.

    Returns (carried names, left as initialised names). The hidden layers always
    carry. The output layer carries only when the pretraining head and the
    downstream head are the same width, which happens for the measured-activity
    objective and for no other: a descriptor head is 207 wide, a
    functional-group head 85, a hidden-features head one per feature of the
    hybrid, and the downstream head is one. Both lists go in the result file, so
    what was carried is read off the file and not assumed.
    """
    own = net.state_dict()
    carried, fresh = [], []
    for name, tensor in own.items():
        source = (state_dict or {}).get(name)
        if source is not None and tuple(source.shape) == tuple(tensor.shape):
            own[name] = source.detach().clone()
            carried.append(name)
        else:
            fresh.append(name)
    net.load_state_dict(own)
    return carried, fresh


def predict_in_batches(net, X, batch_size=BATCH_SIZE):
    """The network's output for every molecule of `X`, one batch at a time.

    `X` is the plain feature matrix on the pretraining scale. The doubled input
    the network takes is built per batch at a fraction of 0.0, so nothing is
    hidden and every flag is 0.
    """
    import torch
    net.eval()
    out = []
    rng = np.random.default_rng(SEED)
    with torch.no_grad():
        for start in range(0, len(X), int(batch_size)):
            rows = np.arange(start, min(start + int(batch_size), len(X)))
            X_in, _block, _index = batch_input(X, rows, 0.0, rng)
            out.append(net(torch.from_numpy(X_in)).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, 1), dtype=np.float32)


# ── The unit ───────────────────────────────────────────────────────────────

def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.json.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(result, indent=1, default=float) + '\n')
    os.replace(tmp, path)


def on_the_pretraining_scale(X, scaler):
    """Her dataset's features on the scale the network was pretrained on.

    The doubled input the network takes -- these values, then one 0 per feature,
    because nothing is hidden when her molecules are fed in -- is built per batch
    by `batch_input` at a fraction of 0.0, so the doubled matrix is never held
    for every molecule at once.
    """
    values = scaler.transform(np.asarray(X, dtype=np.float64))
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def run(a):
    t_start = time.time()
    from kirby.find_best_hybrid import (BUILTIN_METRICS, DEFAULT_N_FOLDS,
                                        _is_geometry_objective, apply_blueprint,
                                        get_model, nested_cv_cache_namespace,
                                        nested_cv_outer_folds)
    from kirby.hybrid import apply_feature_selection
    from kirby.scaling import FeatureScaler
    from kirby.stored_feature_choice import (CHECKPOINT_KEY, feature_pairs,
                                             write_feature_choice)
    from experiments import dataset_policy  # noqa: F401  fills the registry
    from experiments._shared import get_domain_metric, get_fold_best_search
    from experiments.decided_grid import decided_models
    from experiments.noise.noise_helpers import (MOLECULE_MEAN_SEARCH_SUFFIX,
                                                 load_noise_data,
                                                 molecule_mean_data)
    from experiments.orchestrate.plan import MOLECULE_MEAN_SEARCH_DATASETS
    from experiments.papers import plan as P

    ds, fold = a.dataset, a.fold
    n_outer = int(a.n_folds or DEFAULT_N_FOLDS)
    # The objective is part of the unit's name, so the four objectives of one
    # fold write four result files instead of overwriting one.
    unit = P.PRETRAINING_UNIT.format(objective=a.objective, fold=fold)
    out_file = Path(a.output) / f'{ds}__{unit}.json'
    nets_dir = Path(a.output) / f'{ds}__{unit}.networks'
    base = dict(result_schema=RESULT_SCHEMA, dataset=ds, fold=fold,
                n_outer_folds=n_outer, objective=a.objective,
                objective_is=OBJECTIVES[a.objective],
                dropped_objective=DROPPED_OBJECTIVE,
                pretraining_molecules=str(a.pretraining_molecules),
                fractions_hidden=list(a.fractions_hidden),
                model='dnn', hidden_sizes=list(a.hidden_sizes), seed=SEED,
                training_settings={'optimizer': 'adam', 'learning_rate': LEARNING_RATE,
                                   'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
                                   'early_stop_patience': EARLY_STOP_PATIENCE,
                                   'plateau_patience': PLATEAU_PATIENCE,
                                   'plateau_factor': PLATEAU_FACTOR,
                                   'from': 'src/kirby/models/pretrain_chembl_dnn.py'},
                settings_with_no_value_from_her=SETTINGS_WITH_NO_VALUE_FROM_HER,
                search=P.REPS_EXCLUDED_SEARCH,
                search_space=os.environ.get('KIRBY_SEARCH_SPACE'),
                search_pruning=os.environ.get('KIRBY_SEARCH_PRUNING'),
                representations_left_out=os.environ.get('KIRBY_SEARCH_REPS_EXCLUDE'),
                timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    if a.objective == 'rdkit_descriptors':
        base['chemberta_limitation'] = CHEMBERTA_LIMITATION

    def stop(reason, **extra):
        print(f'{ds} fold {fold}: {reason}; skipped', flush=True)
        write_result(out_file, dict(base, result_status='skipped', reason=reason,
                                    seconds=round(time.time() - t_start, 1), **extra))

    domain, task_type_planned, _n = P.dataset_info(ds)
    if domain != 'molecular':
        return stop(f'{ds} is a {domain} dataset. The pretraining molecules are '
                    f'SMILES, and the blueprint of a {domain} dataset takes '
                    f'features of {domain} representations, which cannot be '
                    f'built for them.')

    # ── This fold's molecules, and its blueprint from the fourth search ────
    os.environ.setdefault('KIRBY_NO_COLD_SEARCH', '1')
    data, rep_names = load_noise_data(ds)
    suffix = None
    if ds in MOLECULE_MEAN_SEARCH_DATASETS:
        data = molecule_mean_data(data, ds)
        if data is None:
            return stop('the loader exposes no repeat structure, so there are '
                        'no molecules to search on')
        suffix = MOLECULE_MEAN_SEARCH_SUFFIX
    labels = np.asarray(data['labels'])
    groups = data.get('groups')
    groups = np.asarray(groups) if groups is not None else None
    task_type = data.get('task_type') or 'regression'
    if task_type == 'classification':
        return stop('the network pretrained here has a regression head, and the '
                    'training settings she wrote are for one. A classification '
                    'head is a value she has not written.')

    metric_name, metric_fn, lower = get_domain_metric(data)
    recorded = list(decided_models(ds, TIER))
    if a.model_name not in recorded:
        return stop(f'the model is the DNN (her decision, 2026-12-16), and '
                    f'{a.model_name!r} is not one of the models recorded for '
                    f'{ds} in tests/experiments/decided_grid.json: {recorded}. '
                    f'The search holds no blueprint scored for it.')

    folds = nested_cv_outer_folds(data['reps'], labels, groups, n_outer, SEED,
                                  task_type)
    train_idx, held_out = (np.asarray(x) for x in folds[fold])
    print(f'{ds} fold {fold} of {n_outer}: {len(train_idx)} training molecules, '
          f'{len(held_out)} held out, {len(rep_names)} representations, metric '
          f'{metric_name}', flush=True)

    search, meta = get_fold_best_search(
        data['reps'], labels, groups, train_idx=train_idx, fold_i=fold,
        n_outer_folds=n_outer, downstream_model=a.model_name,
        dataset_name=ds, augmentations=data.get('augmentations'),
        task_type=task_type, seed=SEED, verbose=False, condition_suffix=suffix)
    if search is None:
        return stop(f'the stored {P.REPS_EXCLUDED_SEARCH} search holds no '
                    f'blueprint for model {a.model_name!r} on this fold')
    blueprint = meta['best_config']['blueprint']
    if _is_geometry_objective(getattr(blueprint, 'objective', 'predictive')):
        return stop(f'this fold\'s best blueprint was searched under objective '
                    f'{getattr(blueprint, "objective", None)!r}, which fits no '
                    f'downstream model, so the rebuild below would not '
                    f'reproduce it')
    if metric_name not in BUILTIN_METRICS:
        return stop(f'metric {metric_name!r} is not in BUILTIN_METRICS, so the '
                    f'rebuild has no metric to score its model branch with')
    rebuild_metric = BUILTIN_METRICS[metric_name][0]
    base.update(metric=metric_name, lower_is_better=bool(lower),
                n_molecules=int(len(labels)), n_train=int(len(train_idx)),
                n_heldout=int(len(held_out)),
                blueprint_score_mean=meta['score_mean'],
                blueprint_budget=getattr(blueprint, 'budget', None),
                blueprint_reps=list(getattr(blueprint, 'reps', [])),
                blueprint_allocation=getattr(blueprint, 'allocation_method', None),
                blueprint_importance=getattr(blueprint, 'importance_method', None),
                aug_condition=meta['aug_condition'])
    print(f'blueprint for {a.model_name}: budget '
          f'{getattr(blueprint, "budget", None)} features, representations '
          f'{list(getattr(blueprint, "reps", []))}, {metric_name} '
          f'{meta["score_mean"]:.4f}', flush=True)

    # ── The stored feature choice, from this fold's training molecules ────
    model_instance = get_model(a.model_name, task_type=task_type,
                               n_samples=len(train_idx))
    if model_instance is None:
        return stop(f'get_model({a.model_name!r}) returned None at '
                    f'{len(train_idx)} training molecules, so the rebuild would '
                    f'reproduce a different blueprint')
    train_reps = {k: np.asarray(v)[train_idx] for k, v in data['reps'].items()}
    held_reps = {k: np.asarray(v)[held_out] for k, v in data['reps'].items()}
    train_groups = groups[train_idx] if groups is not None else None
    train_augs = None
    if meta['aug_condition'] != 'none' and data.get('augmentations'):
        train_augs = {k: np.asarray(v)[train_idx]
                      for k, v in data['augmentations'].items()}
    X_train_her, feature_info = apply_blueprint(
        train_reps, blueprint, labels=labels[train_idx], augmentations=train_augs,
        groups=train_groups, model=model_instance, metric_fn=rebuild_metric,
        lower_is_better=None, is_clf=False)
    choice_path = write_feature_choice(
        Path(a.output) / f'{ds}__{unit}.feature_choice.npz',
        feature_info=feature_info, matrix_width=int(X_train_her.shape[1]),
        dataset=ds, fold=fold, n_outer_folds=n_outer, seed=SEED,
        search_namespace=nested_cv_cache_namespace(fold, n_outer, SEED),
        tier=TIER, aug_condition=meta['aug_condition'], model=a.model_name,
        score_mean=meta['score_mean'], score_metric=metric_name,
        lower_is_better=bool(search.lower_is_better), blueprint=blueprint,
        n_train_molecules=int(len(train_idx)), condition_suffix=suffix,
        extra={'step': P.PRETRAINING_STEP, 'objective': a.objective})
    width = int(X_train_her.shape[1])
    pairs = feature_pairs(feature_info)
    base.update(n_features=width, feature_choice=str(choice_path))
    print(f'{ds} fold {fold}: the blueprint takes {width} features; the stored '
          f'choice is {choice_path}', flush=True)

    if feature_info.get('augmentation_info'):
        return stop('this fold\'s blueprint admitted augmentation features, and '
                    'the pretraining molecules have no augmentation donor, so '
                    'the same features cannot be taken from them',
                    augmentation_donors=list(feature_info['augmentation_info']))

    # ── The same features on the pretraining molecules ────────────────────
    needed = [k for k, v in feature_info.items()
              if isinstance(v, dict) and 'selected_indices' in v]
    from find_best_hybrid_molecular import FACTORY_REPS, get_representations
    factory = [r for r in needed if r in FACTORY_REPS]
    if factory:
        return stop(f'this fold\'s blueprint takes features of {factory}, which '
                    f'are built per fold from the dataset\'s own molecules and '
                    f'have no build for another set of molecules')

    smiles = read_pretraining_molecules(a.pretraining_molecules)
    print(f'{ds} fold {fold}: {len(smiles)} pretraining molecules read from '
          f'{a.pretraining_molecules}; building {needed}', flush=True)
    t_build = time.time()
    pre_reps = get_representations(smiles, ','.join(needed))
    missing = [r for r in needed if r not in pre_reps]
    if missing:
        return stop(f'{missing} could not be built on the pretraining '
                    f'molecules, so the stored choice cannot be applied to them')
    X_pre_raw = apply_feature_selection(pre_reps, feature_info)
    del pre_reps
    if int(X_pre_raw.shape[1]) != width:
        return stop(f'the pretraining molecules give {int(X_pre_raw.shape[1])} '
                    f'features and this fold\'s training molecules give {width}')
    build_seconds = round(time.time() - t_build, 1)
    print(f'{ds} fold {fold}: {X_pre_raw.shape[0]} molecules by '
          f'{X_pre_raw.shape[1]} features built in {build_seconds} s', flush=True)

    # ── The pretraining molecules' own 90/10 holdout, and the targets ─────
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(X_pre_raw))
    cut = int(round((1.0 - PRETRAIN_HOLDOUT_SHARE) * len(order)))
    pre_train_rows, pre_holdout_rows = order[:cut], order[cut:]
    training_part = np.zeros(len(X_pre_raw), dtype=bool)
    training_part[pre_train_rows] = True
    if len(pre_train_rows) == 0 or len(pre_holdout_rows) == 0:
        return stop(f'{len(X_pre_raw)} pretraining molecules cannot be split '
                    f'into a training part and a holdout for early stopping')

    scaler = FeatureScaler().fit(np.asarray(X_pre_raw, dtype=np.float64)[pre_train_rows])
    X_pre = np.nan_to_num(
        scaler.transform(np.asarray(X_pre_raw, dtype=np.float64)),
        nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    del X_pre_raw

    target, target_record = None, {}
    if a.objective == 'chembl_activity':
        activity = read_activity_field(a.pretraining_molecules)
        if activity is None:
            return stop(
                f'the {a.objective} objective needs a measured activity for each '
                f'pretraining molecule, and {a.pretraining_molecules} holds '
                f'SMILES only. A file with a pActivity field, the field name of '
                f'pretrain_corpora.CHEMBL_SCHEMA, carries one.')
        if len(activity) != len(X_pre):
            return stop(f'{len(activity)} activities against {len(X_pre)} '
                        f'pretraining molecules in {a.pretraining_molecules}')
        y_mean = float(activity[pre_train_rows].mean())
        y_spread = float(activity[pre_train_rows].std())
        y_spread = y_spread if y_spread > 1e-8 else 1.0
        target = ((activity - y_mean) / y_spread).astype(np.float32)
        target_record = {'kind': OBJECTIVES[a.objective], 'width': 1,
                         'standardised_over': 'the pretraining training part only',
                         'mean': y_mean, 'spread': y_spread}
    elif a.objective == 'rdkit_descriptors':
        from kirby.pretraining_targets import descriptor_targets
        block = descriptor_targets(smiles, descriptor_list=DESCRIPTOR_LIST,
                                   standardize=DESCRIPTOR_STANDARDIZE,
                                   training_part=training_part)
        target = np.asarray(block['values'], dtype=np.float32)
        target_record = {'kind': OBJECTIVES[a.objective],
                         'width': int(target.shape[1]),
                         'descriptor_list': DESCRIPTOR_LIST,
                         'standardize': DESCRIPTOR_STANDARDIZE,
                         'names': list(block['names']),
                         'molecules_rdkit_could_not_parse':
                             int(np.asarray(block['unparsed']).sum()),
                         'entries_not_computed':
                             int(np.asarray(block['not_computed']).sum())}
    elif a.objective == 'rdkit_functional_groups':
        from kirby.pretraining_targets import functional_group_targets
        block = functional_group_targets(smiles)
        target = np.asarray(block['values'], dtype=np.float32)
        target_record = {'kind': OBJECTIVES[a.objective],
                         'width': int(target.shape[1]),
                         'names': list(block['names']),
                         'molecules_rdkit_could_not_parse':
                             int(np.asarray(block['unparsed']).sum()),
                         'entries_not_computed':
                             int(np.asarray(block['not_computed']).sum())}
    else:
        target = X_pre          # the hidden features themselves
        target_record = {'kind': OBJECTIVES[a.objective], 'width': width,
                         'loss_over': HIDING_LOSS_OVER,
                         'binary_feature_handling': HIDING_BINARY_HANDLING}
    out_width = 1 if target.ndim == 1 else int(target.shape[1])
    base.update(target=target_record, output_width=out_width,
                n_pretraining_molecules=int(len(X_pre)),
                n_pretraining_training_part=int(len(pre_train_rows)),
                n_pretraining_holdout=int(len(pre_holdout_rows)),
                feature_build_seconds=build_seconds)

    # ── Her fold's features, on the pretraining scale ─────────────────────
    X_held_her = apply_feature_selection(held_reps, feature_info)
    X_train_her_scaled = on_the_pretraining_scale(X_train_her, scaler)
    X_held_her_scaled = on_the_pretraining_scale(X_held_her, scaler)
    y_train_her = np.asarray(labels[train_idx], dtype=np.float32)
    y_held_her = np.asarray(labels[held_out])

    # ── One network per fraction of features hidden ───────────────────────
    import torch
    from kirby.feature_hiding import hide_features, network_input
    nets_dir.mkdir(parents=True, exist_ok=True)
    per_fraction = {}
    for fraction in a.fractions_hidden:
        key = f'{fraction:g}'
        ckpt_path = nets_dir / f'fraction_{key}.pt'
        print(f'{ds} fold {fold}: fraction {key} of features hidden', flush=True)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            print(f'  read the pretrained network back from {ckpt_path}', flush=True)
        else:
            # The input is twice the blueprint's budget wide: the feature
            # values, then one 0/1 flag per feature. Each batch's half is built
            # inside train_network (batch_input), so the doubled matrix is never
            # held for every molecule at once.
            net = build_network(2 * int(X_pre.shape[1]), out_width,
                                a.hidden_sizes)
            trained = train_network(net, a.objective, X_pre, target,
                                    pre_train_rows, pre_holdout_rows,
                                    fraction_hidden=fraction,
                                    label=f'fraction {key} ')
            ckpt = {'state_dict': trained['state_dict'],
                    'input_width': 2 * int(X_pre.shape[1]),
                    'output_width': out_width,
                    'hidden_sizes': list(a.hidden_sizes),
                    'objective': a.objective,
                    'fraction_hidden': float(fraction),
                    'best_holdout_loss': trained['best_holdout_loss'],
                    'epochs_run': trained['epochs_run'],
                    'seconds': trained['seconds'],
                    'history': trained['history'],
                    'feat_mean': np.asarray(scaler.mean_).tolist(),
                    'feat_scale': np.asarray(scaler.scale_).tolist(),
                    # Which features these weights were trained on, as
                    # (representation name, feature index) pairs in the feature
                    # order of the matrix, under the key
                    # PretrainedDNNRegressor reads. Without it a reader can
                    # only compare widths, and two blueprints of the same
                    # budget take different features.
                    CHECKPOINT_KEY: pairs,
                    'feature_choice_covers_half_the_input': (
                        'the network input is the hidden feature values and '
                        'then one 0/1 flag per feature, so these pairs are its '
                        'first half and the input is twice as wide')}
            if a.objective == 'chembl_activity':
                ckpt['y_mean'] = target_record['mean']
                ckpt['y_spread'] = target_record['spread']
            torch.save(ckpt, ckpt_path)
            print(f'  pretrained in {trained["seconds"]} s over '
                  f'{trained["epochs_run"]} epochs, best holdout loss '
                  f'{trained["best_holdout_loss"]:.5f}; saved {ckpt_path}',
                  flush=True)

        record = {'fraction_hidden': float(fraction),
                  'checkpoint': str(ckpt_path),
                  'pretraining_epochs_run': ckpt['epochs_run'],
                  'pretraining_best_holdout_loss': ckpt['best_holdout_loss'],
                  'pretraining_seconds': ckpt['seconds']}

        # Scenario one: the pretrained weights, no further training.
        if a.objective != 'chembl_activity':
            record['no_further_training'] = {
                'scored': False,
                'reason': (f'the carried output layer predicts {out_width} '
                           f'values per molecule ({target_record["kind"]}), and '
                           f'this dataset\'s label is 1 number per molecule, so '
                           f'the carried network produces no prediction of it. '
                           f'Turning those {out_width} values into one would '
                           f'take a rule she has not written.')}
        else:
            net = build_network(ckpt['input_width'], ckpt['output_width'],
                                ckpt['hidden_sizes'])
            carried, fresh = carry_weights(net, ckpt['state_dict'])
            t0 = time.time()
            pred = predict_in_batches(net, X_held_her_scaled).reshape(-1)
            pred = pred * ckpt['y_spread'] + ckpt['y_mean']
            record['no_further_training'] = {
                'scored': True,
                'heldout_score': float(metric_fn(y_held_her, pred)),
                'carried_parameters': carried,
                'parameters_left_as_initialised': fresh,
                'label_scale': ('the prediction is on the pretraining '
                                'activity\'s scale, put back with the '
                                'pretraining mean and spread'),
                'seconds': round(time.time() - t0, 1)}
            print(f'  no further training: {metric_name} '
                  f'{record["no_further_training"]["heldout_score"]:.4f}',
                  flush=True)

        # Scenario two: the same weights trained further on her dataset.
        net = build_network(ckpt['input_width'], 1, ckpt['hidden_sizes'])
        carried, fresh = carry_weights(net, ckpt['state_dict'])
        y_mean = float(y_train_her.mean())
        y_spread = float(y_train_her.std())
        y_spread = y_spread if y_spread > 1e-8 else 1.0
        y_fit = ((y_train_her - y_mean) / y_spread).astype(np.float32)
        inner_train, inner_holdout = early_stopping_split(
            len(y_fit), train_groups)
        # Nothing is hidden in the further training on her dataset: the flags
        # beside her features are all 0, the way scoring_input builds them.
        trained = train_network(
            net, MEAN_SQUARED_ERROR, X_train_her_scaled, y_fit,
            inner_train, inner_holdout, fraction_hidden=0.0,
            label=f'fraction {key} further ')
        pred = predict_in_batches(net, X_held_her_scaled).reshape(-1)
        pred = pred * y_spread + y_mean
        record['trained_further'] = {
            'scored': True,
            'heldout_score': float(metric_fn(y_held_her, pred)),
            'carried_parameters': carried,
            'parameters_left_as_initialised': fresh,
            'epochs_run': trained['epochs_run'],
            'best_holdout_loss': trained['best_holdout_loss'],
            'early_stopping_split': ('group-aware on the scaffold groups'
                                     if train_groups is not None
                                     else 'a seeded permutation; this dataset '
                                          'has no groups'),
            'seconds': trained['seconds']}
        print(f'  trained further: {metric_name} '
              f'{record["trained_further"]["heldout_score"]:.4f} in '
              f'{trained["seconds"]} s', flush=True)
        per_fraction[key] = record

    write_result(out_file, dict(
        base, result_status='ok', per_fraction=per_fraction,
        seconds=round(time.time() - t_start, 1),
        timestamp=time.strftime('%Y-%m-%dT%H:%M:%S')))
    print(f'{ds} fold {fold}: wrote {out_file} in {time.time() - t_start:.0f} s',
          flush=True)


def early_stopping_split(n, groups):
    """(training positions, holdout positions) for the further training.

    Group-aware when the dataset has scaffold groups, so the early-stopping
    holdout does not share a scaffold with the molecules it stops on
    (dnn_pretrained.py:224-240). A dataset with no groups gets a seeded
    permutation, as that file does.
    """
    if groups is not None:
        from sklearn.model_selection import GroupShuffleSplit
        splitter = GroupShuffleSplit(n_splits=1, test_size=FURTHER_HOLDOUT_SHARE,
                                     random_state=SEED)
        tr, ho = next(splitter.split(np.zeros((n, 1)), None, groups=groups))
        return np.asarray(tr), np.asarray(ho)
    order = np.random.RandomState(SEED).permutation(n)
    cut = int(round((1.0 - FURTHER_HOLDOUT_SHARE) * n))
    return order[:cut], order[cut:]


def fractions(text):
    out = [float(x) for x in str(text).split(',') if str(x).strip()]
    if not out:
        raise argparse.ArgumentTypeError('no fraction given')
    return out


def sizes(text):
    return [int(x) for x in str(text).split(',') if str(x).strip()]


def build_parser():
    """The unit's arguments. Built here, not inside main, so a test can read
    what the worker's argv has to satisfy without running anything."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset')
    ap.add_argument('--fold', type=int, required=True,
                    help='the outer fold this unit runs; one unit per fold')
    ap.add_argument('--objective', required=True, choices=sorted(OBJECTIVES),
                    help='what the network is trained to predict while it is '
                         'pretrained; no default. '
                         + '; '.join(f'{k}: {v}' for k, v in OBJECTIVES.items()))
    ap.add_argument('--pretraining-molecules', required=True,
                    help='the file of molecules the network pretrains on, one '
                         'SMILES per line, in the file\'s own order; no default')
    ap.add_argument('--output', required=True,
                    help='the folder the result file, the stored feature choice '
                         'and the pretrained networks go in')
    ap.add_argument('--fractions-hidden', dest='fractions_hidden',
                    type=fractions, default=[0.15, 0.30, 0.60],
                    help='the fractions of features hidden, one network each '
                         '(Adelaide, 2026-12-16: 0.15, 0.30 and 0.60)')
    ap.add_argument('--hidden-sizes', dest='hidden_sizes', type=sizes,
                    default=[256, 128, 64],
                    help='the DNN\'s hidden sizes (Adelaide, 2026-12-16: 256, '
                         '128, 64)')
    ap.add_argument('--model-name', dest='model_name', default='dnn',
                    help='the model whose blueprint is taken and whose weights '
                         'are carried (Adelaide, 2026-12-16: the DNN)')
    ap.add_argument('--n-folds', type=int, default=None,
                    help='outer folds (default DEFAULT_N_FOLDS)')
    return ap


def main(argv=None):
    run(build_parser().parse_args(argv))


if __name__ == '__main__':
    main()
