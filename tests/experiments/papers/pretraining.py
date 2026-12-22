#!/usr/bin/env python3
"""Pretrain on the selected features for one prediction task, objective and outer fold.

The worker passes the molecule list, training options and fold. Each fold
uses its own DNN blueprint from the selected search, with
mordred, graph_kernel and dimenetpp excluded. Each of the 4 objectives
has a separate result file.

Apply the blueprint to the training molecules and save the feature choice.
Use the same features in the same order on the pretraining molecules and
on the held-out molecules. Build the pretraining features and targets in
batches. Fit the descriptor scaling on the training part only.

Pretrain a DNN for each of the 3 fractions hidden. Save the input identity,
feature choice and weights for restart. Score measured activity before and
after further training. For the other 3 objectives the original network has
multiple outputs per molecule. Record why the original network has no score
and score the single output after further training.

The ledger compares both learning rates after pretraining and from scratch.
The fits from scratch use the same scaled features once per task, objective
and fold, independent of the fraction hidden during pretraining.

The settings and data checks are in pretraining_inputs.py. The ledger holds
each objective until the required settings and files are present.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

# The Papers worker resolves exact local model files before building any
# pretraining features. Do not let a later model import update a cached ref.
if __name__ == '__main__' and os.environ.get('KIRBY_PAPERS_RUN'):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np   # noqa: E402
from experiments.papers import pretraining_inputs as inputs, pretraining_artifacts as artifacts
from experiments.papers import pretraining_storage as storage

SEED = 42
TIER = 'general'
RESULT_SCHEMA = inputs.RESULT_SCHEMA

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

def load_inputs(a):
    path = Path(a.pretraining_molecules)
    opts = a.training_options
    if not isinstance(opts, dict):
        raise ValueError('Training settings are missing')
    supplied = dict(model=a.model_name, fractions_hidden=a.fractions_hidden,
                    hidden_sizes=a.hidden_sizes, losses={a.objective: opts.get('loss')},
                    standardize_features=opts.get('standardize_features'),
                    further_training=opts.get('further_training'))
    if inputs.options(supplied, a.objective) != opts:
        raise ValueError('Unexpected pretraining settings')
    record = inputs.manifest(path, a.objective)
    excluded = inputs.exclusions(record['exclusion_list'])
    if len(excluded) != record['inchikeys_in_exclusion_list']:
        raise ValueError('Exclusion count differs from the eleven prediction tasks')
    with path.open() as fh:
        smiles = [line.rstrip('\r\n') for line in fh]
    if len(smiles) != record['molecules_in_fixed_list'] or not all(smiles):
        raise ValueError('Check the pretraining molecule count')
    activity = None
    if a.objective == 'chembl_activity':
        with Path(str(path) + '.pActivity').open() as fh:
            activity = np.fromiter((float(line) for line in fh), dtype=np.float64)
        if len(activity) != len(smiles) or not np.isfinite(activity).all():
            raise ValueError('Expected one finite pActivity per molecule')
    if inputs.manifest(path, a.objective) != record:
        raise ValueError('Pretraining files changed while reading')
    return record, smiles, activity


def training_settings():
    return dict(optimizer='adam', learning_rate=LEARNING_RATE, epochs=EPOCHS,
                batch_size=BATCH_SIZE, early_stop_patience=EARLY_STOP_PATIENCE,
                plateau_patience=PLATEAU_PATIENCE, plateau_factor=PLATEAU_FACTOR,
                dropout=DROPOUT, gradient_clip=GRAD_CLIP, pretraining_holdout=PRETRAIN_HOLDOUT_SHARE,
                further_holdout=FURTHER_HOLDOUT_SHARE,
                validation_loss='mean_per_scored_prediction',
                **{'from': 'src/kirby/models/pretrain_chembl_dnn.py'})


def check_checkpoint(ckpt, identity, fraction, pairs, *, saving=False):
    if (ckpt.get('identity') != identity or ckpt.get('fraction_hidden') != fraction
            or ckpt.get('feature_choice') != pairs or not ckpt.get('state_dict')
            or any(ckpt.get(k) != identity[k] for k in
                   ('input_width', 'output_width', 'objective', 'hidden_sizes'))):
        raise ValueError('Pretraining checkpoint differs from the current fold or inputs')
    artifacts.check_network(ckpt, identity, saving=saving)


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
    import torch
    import torch.nn as nn
    torch.manual_seed(SEED)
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
    """Compute the loss on one batch of molecules.

    For hidden features, score only the hidden entries.
    The functional group objective can request binary cross entropy.
    A request for mean squared error uses the same loss as further training.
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
                  patience=EARLY_STOP_PATIENCE, label='', check_losses=False):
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
            value = float(loss.item())
            if check_losses and not math.isfinite(value):
                raise ValueError(f'{label}nonfinite training loss at epoch {ran}, batch {n_batches + 1}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            optimizer.step()
            total += value
            n_batches += 1
        net.eval()
        with torch.no_grad():
            holdout_total, predictions = 0.0, 0
            holdout_rng = np.random.default_rng(SEED)
            for batch, start in enumerate(range(0, len(holdout_rows), int(batch_size)), 1):
                rows = holdout_rows[start:start + int(batch_size)]
                loss, count = batch_loss(net, objective, X, target, rows,
                                         fraction_hidden, holdout_rng)
                value = float(loss.item())
                if check_losses and not math.isfinite(value):
                    raise ValueError(f'{label}nonfinite holdout loss at epoch {ran}, batch {batch}')
                # Each batch loss is a mean. For reconstruction only hidden values count.
                holdout_total += value * count
                predictions += count
        if not predictions:
            raise ValueError(f'{label}no scored validation predictions at epoch {ran}')
        holdout_loss = holdout_total / predictions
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
    expected = {name: tuple(tensor.shape) for name, tensor in own.items()}
    weight, bias = list(own)[-2:]
    # Only the last layer can differ, and only in its number of outputs.
    if weight in state_dict and state_dict[weight].ndim == 2:
        width = state_dict[weight].shape[0]
        if width > 1 and expected[bias] == (1,):
            expected[weight] = (width, expected[weight][1])
            expected[bias] = (width,)
    artifacts.check_weights(state_dict, expected)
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
    path = storage.file(Path(path))
    storage.directory(path.parent)
    if result.get('result_schema') in (inputs.FINE_TUNING_SCHEMA, inputs.RESULT_SCHEMA) and path.is_file():
        artifacts.preserve_previous_result(path)
    tmp = storage.file(path.with_suffix(f'.json.tmp.{os.getpid()}'))
    with storage.open_file(tmp, 'w') as handle:
        handle.write(json.dumps(result, indent=1, allow_nan=False, default=float) + '\n')
    os.replace(tmp, path)


def on_the_pretraining_scale(X, scaler):
    """Her dataset's features on the scale the network was pretrained on.

    The doubled input the network takes -- these values, then one 0 per feature,
    because nothing is hidden when her molecules are fed in -- is built per batch
    by `batch_input` at a fraction of 0.0, so the doubled matrix is never held
    for every molecule at once.
    """
    values = scaler.transform(np.asarray(X, dtype=np.float64)) if scaler is not None else X
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def training_count(n):
    """Number of molecules before the early stopping holdout."""
    return int(round((1.0 - PRETRAIN_HOLDOUT_SHARE) * n))


def run(a):
    t_start = time.time()
    from kirby.find_best_hybrid import (BUILTIN_METRICS, DEFAULT_N_FOLDS,
                                        _is_geometry_objective, apply_blueprint,
                                        get_model, nested_cv_cache_namespace,
                                        nested_cv_outer_folds)
    from kirby.hybrid import apply_feature_selection
    from experiments.papers import pretraining_features, pretraining_targets_disk
    from kirby.stored_feature_choice import (CHECKPOINT_KEY, feature_pairs,
                                             write_feature_choice)
    from experiments import dataset_policy  # noqa: F401  fills the registry
    from experiments._shared import get_domain_metric
    from experiments.papers.saved_search import get_fold_best_search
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
    out_file = storage.file(Path(a.output) / f'{ds}__{unit}.json')
    nets_dir = Path(a.output) / f'{ds}__{unit}.networks'
    source = os.environ.get('KIRBY_PRETRAINING_SOURCE', P.REPS_EXCLUDED_SEARCH)
    if os.environ.get('KIRBY_PAPERS_RUN'):
        from experiments.papers import ledger
        if P.blueprint_search(ledger.read_settings(os.environ['KIRBY_PAPERS_RUN'])) != source:
            raise ValueError('Pretraining blueprint source changed after dispatch')
    if source != P.REPS_EXCLUDED_SEARCH and (
            source not in P.BLUEPRINT_SEARCHES or not os.environ.get('KIRBY_PAPERS_RUN')):
        raise ValueError('Expected a verified pretraining search in the Papers run')
    base = dict(result_schema=inputs.result_schema(a.training_options), dataset=ds, fold=fold,
                n_outer_folds=n_outer, objective=a.objective,
                objective_is=OBJECTIVES[a.objective],
                dropped_objective=DROPPED_OBJECTIVE,
                pretraining_molecules=str(a.pretraining_molecules),
                fractions_hidden=list(a.fractions_hidden),
                model='dnn', hidden_sizes=list(a.hidden_sizes), seed=SEED,
                training_settings=training_settings(),
                training_options=a.training_options,
                search=source,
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

    if ds not in P.PRETRAINING_DATASETS or not 0 <= fold < n_outer:
        raise ValueError('Unknown pretraining prediction task or fold')
    pruning = 'calibrated' if source == 'pruned' else 'none'
    if base['search_space'] != 'full' or base['search_pruning'] != pruning:
        raise ValueError(f'Expected the full pretraining space with pruning={pruning}')
    if set((base['representations_left_out'] or '').split(',')) != set(P.REPS_EXCLUDED_REPS):
        raise ValueError('Expected the pretraining search exclusions')

    # Use only the selected search for this outer fold.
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
        return stop(f'the stored {source} search holds no '
                    f'blueprint for model {a.model_name!r} on this fold')
    if os.environ.get('KIRBY_PAPERS_RUN'):
        base['search_inputs_sha256'] = meta['search_inputs_sha256']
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
    pairs = feature_pairs(feature_info)
    from kirby.feature_hiding import hidden_count_per_sample
    for fraction in a.fractions_hidden:
        if a.objective == 'hidden_features' and not hidden_count_per_sample(
                len(pairs), fraction_hidden=fraction):
            raise ValueError(f'{len(pairs)} selected features leave no hidden features '
                             f'at fraction {fraction:g} on {ds} fold {fold}')
    if {name for name, _ in pairs}.intersection(P.REPS_EXCLUDED_REPS):
        raise ValueError('Blueprint uses an excluded view')
    # The saved selection includes views allocated zero features. None of
    # their values enter the network or need building on the molecule list.
    needed = list(dict.fromkeys(k for k, _ in pairs))
    further = dict(a.training_options['further_training'])
    compare_rates = 'learning_rates' in further
    from experiments.papers import pretraining_encoders
    sources = pretraining_encoders.prepare(needed) if compare_rates else {}
    record, smiles, activity = load_inputs(a)
    base['input_manifest'] = record
    identity = {k: base[k] for k in ('dataset', 'fold', 'n_outer_folds', 'objective',
                                     'seed', 'hidden_sizes', 'training_options',
                                     'input_manifest', 'training_settings')}
    if sources:
        base['encoder_sha256'] = identity['encoder_sha256'] = {
            name: encoder.digest for name, encoder in sources.items()}
    if 'search_inputs_sha256' in base:
        identity['search_inputs_sha256'] = base['search_inputs_sha256']
    identity.update(input_width=2 * len(pairs),
                    fold_sha256=hashlib.sha256(train_idx.tobytes()).hexdigest(),
                    heldout_sha256=hashlib.sha256(held_out.tobytes()).hexdigest(),
                    task_sha256=artifacts.fingerprint(dict(
                        labels=labels.tolist(), groups=groups.tolist() if groups is not None else None,
                        metric=metric_name, lower_is_better=bool(lower),
                        features=hashlib.sha256(np.ascontiguousarray(X_train_her)).hexdigest())),
                    blueprint=json.loads(json.dumps(blueprint.to_dict(), default=str)),
                    pairs=pairs)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    nets_dir = nets_dir / key
    artifacts.check_folder(nets_dir)
    storage.directory(nets_dir)
    base['network_id'] = key
    choice_path = storage.file(nets_dir / 'feature_choice.npz')
    tmp_choice = storage.file(choice_path.with_suffix(f'.{os.getpid()}.npz'))
    write_feature_choice(
        tmp_choice,
        feature_info=feature_info, matrix_width=int(X_train_her.shape[1]),
        dataset=ds, fold=fold, n_outer_folds=n_outer, seed=SEED,
        search_namespace=nested_cv_cache_namespace(fold, n_outer, SEED),
        tier=TIER, aug_condition=meta['aug_condition'], model=a.model_name,
        score_mean=meta['score_mean'], score_metric=metric_name,
        lower_is_better=bool(search.lower_is_better), blueprint=blueprint,
        n_train_molecules=int(len(train_idx)), condition_suffix=suffix,
        extra={'step': P.PRETRAINING_STEP, 'objective': a.objective})
    width = int(X_train_her.shape[1])
    artifacts.publish_once(tmp_choice, choice_path)
    artifacts.verify_selection(choice_path, base, dict(
        dataset=ds, fold=fold, n_outer_folds=n_outer, seed=SEED, width=width,
        search_namespace=nested_cv_cache_namespace(fold, n_outer, SEED), tier=TIER,
        aug_condition=meta['aug_condition'], model=a.model_name, score_mean=meta['score_mean'],
        score_metric=metric_name, lower_is_better=bool(lower), blueprint=identity['blueprint'],
        n_train_molecules=len(train_idx), condition_suffix=suffix,
        extra={'step': P.PRETRAINING_STEP, 'objective': a.objective}), pairs)
    base['selection_sha256'] = artifacts.lock_selection(out_file, base, identity)
    base.update(n_features=width, feature_choice=str(choice_path),
                feature_choice_sha256=inputs.digest(choice_path))
    print(f'{ds} fold {fold}: the blueprint takes {width} features; the stored '
          f'choice is {choice_path}', flush=True)

    if feature_info.get('augmentation_info'):
        return stop('this fold\'s blueprint admitted augmentation features, and '
                    'the pretraining molecules have no augmentation donor, so '
                    'the same features cannot be taken from them',
                    augmentation_donors=list(feature_info['augmentation_info']))

    # ── The same features on the pretraining molecules ────────────────────
    from find_best_hybrid_molecular import FACTORY_REPS
    factory = [r for r in needed if r in FACTORY_REPS]
    if factory:
        return stop(f'this fold\'s blueprint takes features of {factory}, which '
                    f'are built per fold from the dataset\'s own molecules and '
                    f'have no build for another set of molecules')

    print(f'{ds} fold {fold}: {len(smiles)} pretraining molecules read from '
          f'{a.pretraining_molecules}; building {needed}', flush=True)
    t_build = time.time()
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(smiles))
    cut = training_count(len(order))
    pre_train_rows, pre_holdout_rows = order[:cut], order[cut:]
    training_part = np.zeros(len(smiles), dtype=bool)
    training_part[pre_train_rows] = True
    if len(pre_train_rows) == 0 or len(pre_holdout_rows) == 0:
        return stop(f'{len(smiles)} pretraining molecules cannot be split '
                    f'into a training part and a holdout for early stopping')

    directory = Path(a.output) / 'inputs'
    # An old whole-list .npy records neither the builder nor its library
    # versions. Matched fits use the resumable, versioned representation files.
    legacy_cache = None if compare_rates else os.environ.get('KIRBY_CACHE_DIR')
    X_pre, scaler, feature_digest = pretraining_features.build(
        smiles, feature_info, {name: int(train_reps[name].shape[1]) for name in needed},
        directory, cache=legacy_cache, train_indices=pre_train_rows,
        standardize=a.training_options['standardize_features'], sources=sources if compare_rates else None)
    if X_pre.shape != (len(smiles), width):
        raise ValueError('Pretraining feature dimensions differ from the stored choice')
    base.update(pretraining_features_sha256=feature_digest)
    identity.update(pretraining_features_sha256=feature_digest)
    build_seconds = round(time.time() - t_build, 1)
    print(f'{ds} fold {fold}: {len(X_pre)} molecules by '
          f'{width} features built in {build_seconds} s', flush=True)

    target, target_record = None, {}
    if a.objective == 'chembl_activity':
        y_mean = float(activity[pre_train_rows].mean())
        y_spread = float(activity[pre_train_rows].std())
        y_spread = y_spread if y_spread > 1e-8 else 1.0
        target = ((activity - y_mean) / y_spread).astype(np.float32)
        target_record = {'kind': OBJECTIVES[a.objective], 'width': 1,
                         'standardised_over': 'the pretraining training part only',
                         'mean': y_mean, 'spread': y_spread}
    elif a.objective in ('rdkit_descriptors', 'rdkit_functional_groups'):
        target, target_record = pretraining_targets_disk.build(
            smiles, a.objective, training_part, directory / 'targets',
            descriptor_list=DESCRIPTOR_LIST, standardize=DESCRIPTOR_STANDARDIZE)
        target_record['kind'] = OBJECTIVES[a.objective]
        identity.update(pretraining_target_cache=Path(target.filename).parent.name)
        base.update(pretraining_target_cache=identity['pretraining_target_cache'])
    else:
        target = X_pre          # the hidden features themselves
        target_record = {'kind': OBJECTIVES[a.objective], 'width': width,
                         'loss_over': HIDING_LOSS_OVER,
                         'binary_feature_handling': HIDING_BINARY_HANDLING}
    del smiles, activity, training_part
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
    y_held_her = np.asarray(labels[held_out])
    y_fit, inner_train, inner_holdout, label_scale = task_labels(labels[train_idx], train_groups)
    # The task scale affects the scores, but not the pretrained weights.
    base['task_label_scale'] = label_scale
    if compare_rates:
        rates = further.pop('learning_rates')
        if further.pop('frozen_layers') != 0 or further.pop('compare_from_scratch') is not True:
            raise ValueError('Compare both starting points with all layers trainable')
    else:
        rates = [further.pop('learning_rate')]

    # ── One network per fraction of features hidden ───────────────────────
    import torch
    from kirby.feature_hiding import hide_features, network_input
    storage.directory(nets_dir)
    identity.update(output_width=out_width, target=target_record)
    identity.update(feature_choice_sha256=base['feature_choice_sha256'],
                    feat_mean=scaler.mean_.tolist() if scaler is not None else [0.] * width,
                    feat_scale=scaler.scale_.tolist() if scaler is not None else [1.] * width)

    def fit_task(label, starting_weights=None):
        """Use the same task inputs and split for both starting points."""
        net = build_network(identity['input_width'], 1, a.hidden_sizes)
        if starting_weights is None:
            carried, fresh = [], list(net.state_dict())
        else:
            carried, fresh = carry_weights(net, starting_weights)
        scores = {}
        if compare_rates:
            # Preserve the freshly initialised output layer as well as all carried weights.
            initial = {name: value.detach().clone() for name, value in net.state_dict().items()}
            expected = artifacts.shapes(identity['input_width'], a.hidden_sizes, 1)
        for rate in rates:
            if compare_rates:
                net.load_state_dict(initial)
                net.zero_grad()
                net.train()
                if any(not param.requires_grad for param in net.parameters()):
                    raise ValueError('Every layer must train at both learning rates')
                torch.manual_seed(SEED)
                initial_hash = artifacts.check_weights(net.state_dict(), expected)
            # train_network starts Adam, the scheduler and the seeded batch order afresh.
            trained = train_network(
                net, MEAN_SQUARED_ERROR, X_train_her_scaled, y_fit,
                inner_train, inner_holdout, fraction_hidden=0.0,
                label=f'{label} at {rate:g} ', learning_rate=rate,
                check_losses=compare_rates, **further)
            pred = predict_in_batches(net, X_held_her_scaled).reshape(-1)
            pred = pred * label_scale['scale'] + label_scale['mean']
            score = {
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
            if compare_rates:
                score.update(learning_rate=rate, frozen_layers=0,
                             history=trained['history'],
                             initial_weights_sha256=initial_hash,
                             early_stopping_split_sha256=label_scale['early_stopping_split_sha256'])
            scores[f'{rate:g}'] = score
            print(f'  {label} at {rate:g}: {metric_name} '
                  f'{score["heldout_score"]:.4f} in {trained["seconds"]} s', flush=True)
        return scores if compare_rates else scores[f'{rates[0]:g}']

    per_fraction = {}
    for fraction in a.fractions_hidden:
        key = f'{fraction:g}'
        ckpt_path = storage.file(nets_dir / f'fraction_{key}.pt')
        if ckpt_path.is_symlink():
            raise ValueError('Linked pretraining checkpoint')
        print(f'{ds} fold {fold}: fraction {key} of features hidden', flush=True)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            check_checkpoint(ckpt, identity, fraction, pairs)
            print(f'  read the pretrained network back from {ckpt_path}', flush=True)
        else:
            # The input is twice the blueprint's budget wide: the feature
            # values, then one 0/1 flag per feature. Each batch's half is built
            # inside train_network (batch_input), so the doubled matrix is never
            # held for every molecule at once.
            net = build_network(2 * int(X_pre.shape[1]), out_width,
                                a.hidden_sizes)
            loss = a.training_options['loss']
            objective = MEAN_SQUARED_ERROR if loss == MEAN_SQUARED_ERROR else a.objective
            trained = train_network(net, objective, X_pre, target,
                                    pre_train_rows, pre_holdout_rows,
                                    fraction_hidden=fraction, check_losses=True,
                                    label=f'fraction {key} ')
            ckpt = {'state_dict': trained['state_dict'], 'identity': identity,
                    'input_width': 2 * int(X_pre.shape[1]),
                    'output_width': out_width,
                    'hidden_sizes': list(a.hidden_sizes),
                    'objective': a.objective,
                    'fraction_hidden': float(fraction),
                    'best_holdout_loss': trained['best_holdout_loss'],
                    'epochs_run': trained['epochs_run'],
                    'seconds': trained['seconds'],
                    'history': trained['history'],
                    'feat_mean': identity['feat_mean'],
                    'feat_scale': identity['feat_scale'],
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
            check_checkpoint(ckpt, identity, fraction, pairs, saving=True)
            tmp = storage.file(ckpt_path.with_suffix(f'.{os.getpid()}.part'))
            with storage.open_file(tmp, 'wb') as handle:
                torch.save(ckpt, handle)
            artifacts.publish_once(tmp, ckpt_path)
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            check_checkpoint(ckpt, identity, fraction, pairs)
            print(f'  pretrained in {trained["seconds"]} s over '
                  f'{trained["epochs_run"]} epochs, best holdout loss '
                  f'{trained["best_holdout_loss"]:.5f}; saved {ckpt_path}',
                  flush=True)

        record = {'fraction_hidden': float(fraction),
                  'checkpoint': str(ckpt_path),
                  'checkpoint_sha256': inputs.digest(ckpt_path),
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

        field = 'trained_further_by_learning_rate' if compare_rates else 'trained_further'
        record[field] = fit_task(f'fraction {key} further', ckpt['state_dict'])
        per_fraction[key] = record

    if compare_rates:
        base['from_scratch_by_learning_rate'] = fit_task('from scratch')

    completed = dict(
        base, result_status='ok', per_fraction=per_fraction,
        seconds=round(time.time() - t_start, 1),
        timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    artifacts.verify_result(completed, out_file, publish=True)
    write_result(out_file, completed)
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


def task_labels(outer_training_labels, groups):
    """Standardise training and validation labels using only the labels that update weights."""
    labels = np.asarray(outer_training_labels, dtype=np.float32)
    train, validation = early_stopping_split(len(labels), groups)
    if not len(train) or not len(validation):
        raise ValueError('Task training requires both training and validation molecules')
    fitted = labels[train]
    mean, std = float(fitted.mean()), float(fitted.std())
    scale = std if std > 1e-8 else 1.0
    record = dict(fit_on=artifacts.TASK_LABEL_SCALE, n_training=len(train),
                  n_validation=len(validation), mean=mean, standard_deviation=std, scale=scale,
                  early_stopping_split_sha256=artifacts.fingerprint(
                      dict(train=train.tolist(), holdout=validation.tolist())))
    return ((labels - mean) / scale).astype(np.float32), train, validation, record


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
    ap.add_argument('--training-options', type=json.loads)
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
