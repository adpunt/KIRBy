#!/usr/bin/env python3
"""The sweep over her four is-this-a-cliff classifiers.

HER INSTRUCTION, 2026-11-28: "lets test these. That's what the next interactive session
shuold test, try differnet models (ideally using the onfiugrations mentioned in papers), use
the respective datasets. This is its own sweep. The best will go forward to be used in the
paper 3 experiments" and "Feel free to test a good amount".

WHAT ONE ROW IS. One row is one classifier, on one target, on one fold, scored on one group of
held-out pairs. The groups are `both_seen`, `one_seen` and `neither_seen`, which say how many
of a pair's two molecules were among the fold's training molecules. `neither_seen` is the only
group with no leakage. CORRECTED 2026-12-16: an earlier version of this docstring said the
published accuracies of 80 to 90 per cent came from scoring mostly on `both_seen`. The kinase
paper behind that sentence (Agboola et al., Bioorg. Chem. 181:110406, 2026) fits no support
vector machine and reports no accuracy. What it reports supports these three groups with a
different model and metric: a random forest's mean average precision over 20 kinases falls from
0.821 under random splits of pairs to 0.309 when pairs are grouped by scaffold and 0.211 when
grouped by molecular component. Tamura, Miyao and Bajorath (J. Cheminform. 15:4, 2023) report
the same direction on their own data: a median Matthews correlation "of up to ~ 0.5" on a random
split of pairs, falling to "less than 0.25" once compound overlap between training and test
pairs is removed.

WHAT IS FITTED ON WHAT. The molecules are split first, by Bemis-Murcko scaffold, using this
lab's own splitter. A classifier is fitted only on the pairs whose two molecules are both
training molecules, so no held-out molecule is seen while fitting.

THE AXES, all of them read from CLIFF_SETTINGS.json, every one shipping as "all":

  pair_classifier_kinds   per_molecule, mmp_kernel, pair_vector, twin
  pair_potency_cutoffs    1.0 and 2.0 log units
  pair_label_rules        threshold and excluded_middle
  pair_inputs             sum_absdiff, concat, absdiff  (pair_vector only)
  pair_vector_models      knn, rf, lightgbm, xgboost, svm, dnn  (pair_vector only)
  pair_training_scope      per_target and pooled

Narrow a session with --representations, --models, --kinds and --targets. Narrowing is for a
four-hour session, not a decision: the settings file is what says which values the study
covers.

WHAT IS NOT IN HERE. Her hybrid representations. Her words of 2026-11-28: "obviously I'll
want to try this with hybrids in the full set of experiments". The hybrids are built by a
per-fold search on her own five datasets, not on MoleculeACE's targets, so they enter when
this sweep's winner is carried into the Paper 3 experiments. The matched molecular pair kernel
cannot take a hybrid as published in any case: a Tanimoto kernel is defined on 0/1
fingerprints and a hybrid representation is a weighted real-valued distance.

    srun --clusters=arc -c 16 --mem=64G -t 4:00:00 --pty /bin/bash
    python tests/experiments/cliffs/cliff_classifier_sweep.py \
        --output /data/stat-ecr/scat9264/cliff_pair_sweep
"""
from __future__ import annotations

import argparse
from functools import cache
from itertools import product
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for _p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments.cliffs import cliff_pairs as CP              # noqa: E402
from experiments.cliffs import cliff_classifiers as CC        # noqa: E402
from experiments.cliffs import moleculeace_agreement as MA    # noqa: E402
from experiments.cliffs import settings as S                  # noqa: E402
from experiments.cliffs import pair_checkpoints as saved      # noqa: E402

from experiments.cliffs.cliff_run_progress import (summarise, print_comparison,
                                                   read_attempts)

OUT_DEFAULT = Path('tests/results/comparisons')

#: A fold's training pairs must hold at least this many of each class for a classifier to be
#: fitted at all. Below it the fold is recorded as refused, with the two counts.
MIN_PER_CLASS = 5


def _settings(stored=None):
    """The six sweep axes, each as the list of values to run."""
    stored = S.read() if stored is None else stored
    return {name: list(S.values(name, stored)) for name in (
        'pair_classifier_kinds', 'pair_potency_cutoffs', 'pair_label_rules',
        'pair_inputs', 'pair_vector_models', 'pair_training_scope')}


def _load_target(name, data_dir, rep_dir):
    """One target's molecules, potencies, representations, scaffold groups and flag."""
    import pandas as pd

    csv = Path(data_dir) / f'{name}.csv'
    npz = Path(rep_dir) / f'sim_{name}.npz'
    if not csv.exists():
        return {'refused': f'no csv at {csv}'}
    if not npz.exists():
        return {'refused': f'no npz at {npz}: build_moleculeace.py has not '
                           f'run on this target'}
    frame = pd.read_csv(csv)
    with np.load(npz, allow_pickle=False) as store:
        if not np.array_equal(store['smiles'], frame['smiles'].to_numpy()):
            return {'refused': f'{name} SMILES differ between {csv} and {npz}'}
        reps = {k: store[k] for k in store.files
                if k not in ('smiles', 'y', 'groups', 'tanimoto', 'desc')}
        return {'smiles': frame['smiles'].tolist(),
                'y': frame['y [pEC50/pKi]'].to_numpy(dtype=float),
                'theirs': frame['cliff_mol'].to_numpy(dtype=int),
                'reps': reps, 'groups': store['groups'],
                'desc': store['desc'] if 'desc' in store.files else None}


def _fragment_blocks(pairs):
    """The three fingerprint blocks the matched molecular pair kernel needs."""
    return {'core': CC.fragment_fingerprints(pairs['core']),
            'sub_i': CC.fragment_fingerprints(pairs['sub_i']),
            'sub_j': CC.fragment_fingerprints(pairs['sub_j'])}


def _lazy_blocks(pairs):
    @cache
    def load():
        return _fragment_blocks(pairs)
    return load


def _subset_pairs(pairs, mask):
    """The pairs the mask selects, as the same shape of dict."""
    mask = np.asarray(mask, dtype=bool)
    return {'i': pairs['i'][mask], 'j': pairs['j'][mask],
            'core': [c for c, keep in zip(pairs['core'], mask) if keep],
            'sub_i': [c for c, keep in zip(pairs['sub_i'], mask) if keep],
            'sub_j': [c for c, keep in zip(pairs['sub_j'], mask) if keep],
            'delta': pairs['delta'][mask]}


def _canonical_order(smiles):
    """A sortable key per molecule, so `concat` does not encode the dataset's order."""
    from rdkit import Chem
    out = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        out.append(Chem.MolToSmiles(mol) if mol is not None else smi)
    return out


def _target_scores(target, data, indices, actual, predicted, threshold):
    """Score each target separately after fitting on all training targets."""
    if 'target_names' not in data:
        yield target, CC.scores(actual, predicted, threshold=threshold)
        return
    names = data['target_names'][indices]
    for name in np.unique(names):
        selected = names == name
        yield str(name), CC.scores(actual[selected], np.asarray(predicted)[selected],
                                   threshold=threshold)


def _pair_split(pairs, fold_i, train_idx, n_molecules):
    """Use the same training and held-out pairs for fitting and workload checks."""
    groups = CP.pair_groups(pairs, train_idx, n_molecules)
    # A training pair must have both molecules among the fold's training molecules. If every
    # such pair were fitted on, the both_seen group would be empty and the published
    # leakage-rich setting would have no number here, so a fixed share of the both_seen pairs
    # is held out instead. The share is chosen by the pair's own molecule indices, not at
    # random, so the same pairs are held out on every classifier and every repeat.
    both = np.where(groups['both_seen'])[0]
    keep_back = both[(pairs['i'][both] * 31 + pairs['j'][both]) % 5 == fold_i % 5]
    train_mask = groups['both_seen'].copy()
    train_mask[keep_back] = False
    held_out = {'both_seen': np.zeros(len(train_mask), dtype=bool),
                'one_seen': groups['one_seen'],
                'neither_seen': groups['neither_seen']}
    held_out['both_seen'][keep_back] = True
    return train_mask, held_out


def _rows_for_fold(target, fold_i, train_idx, val_idx, data, pairs, blocks,
                   axes, reps_wanted, order_key, verbose, *, fits=None):
    """Every classifier on one fold of one target."""
    rows, errors = [], {}
    train_mask, held_out = _pair_split(pairs, fold_i, train_idx, len(data['smiles']))

    def recovered(key):
        scores = fits.get(key) if fits is not None else None
        if scores:
            rows.extend(scores)
        return bool(scores)

    def completed(key, scores):
        if fits is not None:
            fits.save(key, scores)
        rows.extend(scores)

    for cutoff in axes['pair_potency_cutoffs']:
        for rule in axes['pair_label_rules']:
            label, kept = CP.pair_labels(pairs['delta'], cutoff, rule)
            fit_mask = train_mask & kept
            y_fit = label[fit_mask]
            n_pos = int(y_fit.sum())
            n_neg = int(len(y_fit) - n_pos)
            if n_pos < MIN_PER_CLASS or n_neg < MIN_PER_CLASS:
                errors[f'fold{fold_i}|cutoff{cutoff}|{rule}'] = (
                    f'the fold\'s training pairs hold {n_pos} cliff pairs and '
                    f'{n_neg} non-cliff pairs, and {MIN_PER_CLASS} of each is '
                    f'the floor')
                continue

            def record(kind, model, representation, pair_input, score_of,
                       threshold, chosen=None):
                # All three groups must be scored by the same fitted model.
                test = kept & ~train_mask
                if not test.any():
                    errors[f'fold{fold_i}|cutoff{cutoff}|{rule}'] = 'no held-out pairs'
                    return
                key = kind, model, representation, pair_input, cutoff, rule
                if recovered(key):
                    return
                try:
                    predictions = np.asarray(score_of(test))
                    if predictions.shape != (int(test.sum()),) or not np.isfinite(predictions).all():
                        raise ValueError('Expected one finite prediction per held-out pair')
                except Exception as exc:
                    errors[f'fold{fold_i}|cutoff{cutoff}|{rule}|{kind}|'
                           f'{model}|{representation}|{pair_input}'] = (
                               f'{type(exc).__name__}: {exc}')
                    return
                scores = []
                for group_name, group_mask in held_out.items():
                    sel = group_mask & kept
                    if not sel.any():
                        continue
                    y_true = label[sel]
                    y_score = predictions[group_mask[test]]
                    for scored, metrics in _target_scores(
                            target, data, pairs['i'][sel], y_true, y_score, threshold):
                        scores.append({
                            'target': scored, 'fold': int(fold_i),
                            'classifier_kind': kind, 'model': model,
                            'representation': representation,
                            'pair_input': pair_input,
                            'potency_cutoff_log_units': float(cutoff),
                            'label_rule': rule,
                            'held_out_group': group_name,
                            'n_training_pairs': int(fit_mask.sum()),
                            'n_training_cliff_pairs': n_pos,
                            'chosen_C': (chosen or {}).get('value'),
                            **metrics})
                completed(key, scores)

            # ---- the matched molecular pair kernel -------------------------
            if 'mmp_kernel' in axes['pair_classifier_kinds']:
                chosen_c = {}

                def kernel_scores(sel, _c=chosen_c):
                    CC.check_mmp_memory(len(y_fit))
                    values = blocks() if callable(blocks) else blocks
                    train_blocks = {k: v[fit_mask] for k, v in values.items()}
                    test_blocks = {k: v[sel] for k, v in values.items()}
                    got, picked = CC.fit_mmp_kernel_svm(train_blocks, test_blocks, y_fit)
                    _c['value'] = picked
                    return got

                record('mmp_kernel', 'svm', 'core and substituent ecfp4 at '
                       f'{CC.FRAGMENT_BITS} bits', 'mmp_kernel',
                       kernel_scores, 0.0, chosen=chosen_c)

            # ---- a classifier on a pair vector -----------------------------
            if 'pair_vector' in axes['pair_classifier_kinds']:
                for rep_name in reps_wanted:
                    X = data['reps'][rep_name]
                    for how in axes['pair_inputs']:
                        # Resumed fits do not require large pair vectors.
                        vectors = V_fit = None
                        for model_name in axes['pair_vector_models']:
                            def vector_scores(sel, _m=model_name):
                                nonlocal vectors, V_fit
                                if vectors is None:
                                    vectors = CC.pair_vectors(X, pairs, how, order_key=order_key)
                                    V_fit = vectors[fit_mask]
                                return CC.fit_pair_vector_model(
                                    _m, V_fit, y_fit, vectors[sel])
                            record('pair_vector', model_name, rep_name, how,
                                   vector_scores, 0.5)
                        vectors = V_fit = None

            # ---- the twin network ------------------------------------------
            if 'twin' in axes['pair_classifier_kinds']:
                for rep_name in reps_wanted:
                    X = data['reps'][rep_name]
                    fit_pairs = _subset_pairs(pairs, fit_mask)

                    def twin_scores(sel, _X=X, _fp=fit_pairs):
                        return CC.fit_twin_network(
                            _X, _fp, y_fit, _subset_pairs(pairs, sel))
                    record('twin', 'twin_network', rep_name, 'twin',
                           twin_scores, 0.0)

    # ---- the per-molecule comparison, scored on molecules not pairs --------
    if 'per_molecule' in axes['pair_classifier_kinds']:
        theirs = data['theirs']
        y_tr = theirs[train_idx]
        if len(set(y_tr.tolist())) > 1:
            for rep_name in reps_wanted:
                X = data['reps'][rep_name]
                for model_name in axes['pair_vector_models']:
                    key = 'per_molecule', model_name, rep_name
                    if recovered(key):
                        continue
                    try:
                        got = np.asarray(CC.fit_pair_vector_model(
                            model_name, X[train_idx], y_tr, X[val_idx]))
                        if got.shape != (len(val_idx),) or not np.isfinite(got).all():
                            raise ValueError('Expected one finite prediction per held-out molecule')
                    except Exception as exc:
                        errors[f'fold{fold_i}|per_molecule|{model_name}|'
                               f'{rep_name}'] = f'{type(exc).__name__}: {exc}'
                        continue
                    scores = []
                    for scored, metrics in _target_scores(
                            target, data, val_idx, theirs[val_idx], got, 0.5):
                        scores.append({
                            'target': scored, 'fold': int(fold_i),
                            'classifier_kind': 'per_molecule',
                            'model': model_name, 'representation': rep_name,
                            'pair_input': None,
                            'potency_cutoff_log_units': None,
                            'label_rule': "MoleculeACE's own cliff_mol flag",
                            'held_out_group': 'held_out_molecules',
                            'n_training_pairs': None,
                            'n_training_cliff_pairs': None,
                            **metrics})
                    completed(key, scores)
        else:
            errors[f'fold{fold_i}|per_molecule'] = 'only one class among training molecules'

    if verbose:
        best = max((r for r in rows
                    if r['held_out_group'] == 'neither_seen'
                    and r.get('matthews_correlation') is not None),
                   key=lambda r: r['matthews_correlation'], default=None)
        line = f'    fold {fold_i} | {len(rows)} scores'
        if fits is not None:
            line += f' | {fits.reused} fits recovered'
        if best is not None:
            line += (f', best on pairs with neither molecule seen: '
                     f'{best["classifier_kind"]}/{best["model"]}/'
                     f'{best["representation"]} '
                     f'{best["matthews_correlation"]:.4f}')
        print(line, flush=True)
    return rows, errors


def _planned_scores(target, fold, train, held, data, pairs, axes, reps):
    """Count each available held-out group before fitting or reading any scores."""
    def groups(name, indices, labels):
        if not len(indices):
            return []
        if 'target_names' not in data:
            return [(target, name, len(indices), int(labels.sum()))]
        names, inverse, counts = np.unique(data['target_names'][indices],
                                           return_inverse=True, return_counts=True)
        positive = np.bincount(inverse, weights=labels, minlength=len(names))
        return [(str(t), name, int(n), int(p))
                for t, n, p in zip(names, counts, positive, strict=True)]

    plan = {}
    kinds = axes['pair_classifier_kinds']
    if 'per_molecule' in kinds:
        required = groups('held_out_molecules', held, data['theirs'][held])
        for model, rep in product(axes['pair_vector_models'], reps):
            plan['per_molecule', model, rep] = required
    _, tests = _pair_split(pairs, fold, train, len(data['smiles']))
    for cutoff, rule in product(axes['pair_potency_cutoffs'], axes['pair_label_rules']):
        labels, keep = CP.pair_labels(pairs['delta'], cutoff, rule)
        required = []
        for group, mask in tests.items():
            selected = mask & keep
            required.extend(groups(group, pairs['i'][selected], labels[selected]))
        if 'mmp_kernel' in kinds:
            rep = f'core and substituent ecfp4 at {CC.FRAGMENT_BITS} bits'
            plan['mmp_kernel', 'svm', rep, 'mmp_kernel', cutoff, rule] = required
        if 'twin' in kinds:
            for rep in reps:
                plan['twin', 'twin_network', rep, 'twin', cutoff, rule] = required
        if 'pair_vector' in kinds:
            for model, rep, how in product(axes['pair_vector_models'], reps, axes['pair_inputs']):
                plan['pair_vector', model, rep, how, cutoff, rule] = required
    return plan


def _fold_result(checkpoint, target, fold, *args, coverage=None):
    if checkpoint is None:
        return _rows_for_fold(target, fold, *args)
    directory, identity = checkpoint
    identity = saved.for_target(identity, target)
    expected = None
    counts = {}
    if coverage is not None:
        train, held, data, pairs, _, axes, reps, _, _ = args
        expected = _planned_scores(target, fold, train, held, data, pairs, axes, reps)
        counts[str(fold)] = saved.coverage(expected)
        coverage.update(counts)
    path = directory / f'cliff_classifier_sweep.{target}.fold{fold}.json'
    if path.is_file():
        try:
            earlier = json.loads(path.read_bytes())
        except (ValueError, RecursionError):
            earlier = None
        if (saved.complete(earlier, identity, target, [fold])
                and earlier.get('_expected_scores') == counts):
            return earlier['rows'], earlier['errors']
    fits = saved.Fits(path.with_suffix('.fits.jsonl'), identity, target, fold, expected)
    rows, errors = _rows_for_fold(target, fold, *args, fits=fits)
    saved.publish(path, saved.sealed(dict(_identity=identity, target=target, rows=rows,
                                          errors=errors, _expected_scores=counts)))
    return rows, errors


def run_target(name, data_dir, rep_dir, axes, reps_wanted=None, verbose=True, checkpoint=None):
    """Every row for one target."""
    started = time.time()
    data = _load_target(name, data_dir, rep_dir)
    if 'refused' in data:
        return {'target': name, 'refused': data['refused'], 'rows': []}

    reps = sorted(data['reps'])
    if reps_wanted:
        missing = [r for r in reps_wanted if r not in data['reps']]
        if missing:
            return {'target': name,
                    'refused': f'the npz has no {missing}; it has {reps}',
                    'rows': []}
        reps = list(reps_wanted)

    if verbose:
        print(f'  {name}: {len(data["smiles"])} molecules, '
              f'{len(reps)} representations', flush=True)

    pairs = CP.build_pairs(data['smiles'], data['y'])
    if len(pairs['i']) == 0:
        return {'target': name,
                'refused': 'no two molecules share a core under one cut',
                'rows': []}
    blocks = (_lazy_blocks(pairs)
              if 'mmp_kernel' in axes['pair_classifier_kinds'] else None)
    order_key = _canonical_order(data['smiles'])
    folds = MA.scaffold_folds(data['reps'], data['y'], data['groups'])

    rows, errors = [], {}
    if verbose:
        print(f'    {len(pairs["i"])} pairs over '
              f'{pairs["n_molecules_paired"]} molecules', flush=True)
    coverage = {}
    for fold_i, train_idx, val_idx in folds:
        got, bad = _fold_result(checkpoint, name, fold_i, train_idx, val_idx, data,
                                pairs, blocks, axes, reps, order_key, verbose, coverage=coverage)
        rows.extend(got)
        errors.update(bad)

    return {'target': name, 'n_molecules': len(data['smiles']),
            'n_pairs': int(len(pairs['i'])),
            'n_molecules_paired': int(pairs['n_molecules_paired']),
            'representations': reps, 'rows': rows, 'errors': errors, '_expected_scores': coverage,
            'seconds': round(time.time() - started, 1)}


def _combined_scaffolds(order):
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles as scaffold

    return np.asarray([scaffold(s) for s in order])


def _combined_inputs(names, datasets, reps, *, groups=None):
    """Use the same target order for the scaffold split and the molecule indices."""
    combined = {'smiles': [s for d in datasets for s in d['smiles']],
                'reps': {key: np.concatenate([d['reps'][key] for d in datasets])
                         for key in reps}}
    combined['target_names'] = np.repeat(names, [len(d['y']) for d in datasets])
    for key in ('y', 'theirs'):
        combined[key] = np.concatenate([d[key] for d in datasets])
    order = None
    if groups is None:
        order = _canonical_order(combined['smiles'])
        groups = _combined_scaffolds(order)
    folds = MA.scaffold_folds(combined['reps'], combined['y'], groups)
    return combined, order, folds


def _combined_pairs(datasets, parts, keys=('i', 'j', 'delta', 'core', 'sub_i', 'sub_j')):
    """Offset the molecule indices within each target. No pair crosses a target boundary."""
    offset = 0
    shifted = []
    for d, part in zip(datasets, parts, strict=True):
        shifted.append(dict(part, i=part['i'] + offset, j=part['j'] + offset))
        offset += len(d['smiles'])
    return {k: np.concatenate([p[k] for p in shifted]) for k in keys}


def run_pooled(names, data_dir, rep_dir, axes, reps_wanted, verbose, checkpoint=None):
    """Fit on pairs from all targets. No pair crosses a target boundary."""
    datasets = [_load_target(n, data_dir, rep_dir) for n in names]
    for dataset in datasets:
        if 'refused' in dataset:
            raise ValueError(dataset['refused'])
    reps = reps_wanted or sorted(set.union(*(set(d['reps']) for d in datasets)))
    combined, order, folds = _combined_inputs(names, datasets, reps)
    pairs = _combined_pairs(datasets, (CP.build_pairs(d['smiles'], d['y']) for d in datasets))
    blocks = (_lazy_blocks(pairs)
              if 'mmp_kernel' in axes['pair_classifier_kinds'] else None)
    rows, errors = [], {}
    coverage = {}
    for i, train, test in folds:
        got, bad = _fold_result(checkpoint, 'pooled', i, train, test, combined, pairs,
                                blocks, axes, reps, order, verbose, coverage=coverage)
        rows.extend(got)
        errors.update(bad)
    return {'target': 'pooled', 'targets': names, 'rows': rows, 'errors': errors,
            '_expected_scores': coverage}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--targets', default=None,
                    help='comma-separated target names; the default is every '
                         'csv in the data directory')
    ap.add_argument('--representations', default=None,
                    help='comma-separated; the default is every one in the npz')
    ap.add_argument('--kinds', default=None,
                    help='comma-separated classifier kinds, to narrow a '
                         'session below what the settings file covers')
    ap.add_argument('--models', default=None,
                    help='comma-separated registry models, same purpose')
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--rep-dir', default=None)
    ap.add_argument('--output', default=str(OUT_DEFAULT))
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--check-workload', action='store_true',
                    help='report training counts, registry limits and kernel memory without fitting')
    ap.add_argument('--check-cpus', type=int, help='CPUs for counting pairs without fitting')
    a = ap.parse_args(argv)
    if a.check_cpus is not None and (not a.check_workload or a.check_cpus < 1):
        ap.error('Use --check-cpus with --check-workload and a positive CPU count')

    data_dir = Path(a.data_dir or MA.CSV_DIR)
    rep_dir = Path(a.rep_dir or MA.REP_DIR)

    try:
        axes = _settings()
    except S.Unset as exc:
        print(f'REFUSED: {exc}')
        return 2
    if a.kinds:
        axes['pair_classifier_kinds'] = [k.strip() for k in a.kinds.split(',')]
    if a.models:
        axes['pair_vector_models'] = [m.strip() for m in a.models.split(',')]

    names = ([t.strip() for t in a.targets.split(',')] if a.targets
             else sorted(p.stem for p in data_dir.glob('CHEMBL*.csv')))
    if not names:
        print(f'REFUSED: no CHEMBL*.csv under {data_dir}')
        return 2
    reps_wanted = ([r.strip() for r in a.representations.split(',')]
                   if a.representations else None)
    if a.check_workload:
        from experiments.cliffs import pair_workload
        return pair_workload.report(sys.modules[__name__], names, data_dir, rep_dir,
                                    axes, reps_wanted, a.check_cpus or 1)

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    with saved.writer(out_dir):
        return _sweep(out_dir, data_dir, rep_dir, names, axes, reps_wanted, not a.quiet)


def _sweep(out_dir, data_dir, rep_dir, names, axes, reps_wanted, verbose):
    partial = out_dir / 'cliff_classifier_sweep.partial.jsonl'

    print(f'{len(names)} target(s), classifiers '
          f'{axes["pair_classifier_kinds"]}, cutoffs '
          f'{axes["pair_potency_cutoffs"]} log units, label rules '
          f'{axes["pair_label_rules"]}', flush=True)

    smoke = os.environ.get('KIRBY_PAPER3_SMOKE') == '1'
    identity = saved.identity(names, data_dir, rep_dir, axes, reps_wanted, smoke)
    folds = [0] if smoke else range(MA.N_FOLDS)
    done = {}
    for got in read_attempts(partial):
        if not isinstance(got, dict) or not isinstance(got.get('_identity'), dict):
            continue
        name = got.get('target')
        if not isinstance(name, str) or name not in (*names, 'pooled'):
            continue
        request = saved.for_target(identity, name)
        if got.get('_identity') != request:
            continue
        if saved.complete(got, request, name, folds):
            done[name] = got
        else:
            done.pop(name, None)

    checkpoint = out_dir, identity
    started, results = time.time(), []
    tasks = []
    if 'per_target' in axes['pair_training_scope']:
        tasks.extend(names)
    if 'pooled' in axes['pair_training_scope']:
        tasks.append('pooled')
    for position, name in enumerate(tasks, start=1):
        if name in done:
            results.append(done[name])
            print(f'  [{position}/{len(tasks)}] {name}: already done',
                  flush=True)
            continue
        print(f'  [{position}/{len(tasks)}] {name}', flush=True)
        task_start = time.time()
        try:
            if name == 'pooled':
                got = run_pooled(names, data_dir, rep_dir, axes, reps_wanted, verbose, checkpoint)
            else:
                got = run_target(name, data_dir, rep_dir, axes, reps_wanted,
                                 verbose=verbose, checkpoint=checkpoint)
        except Exception as exc:
            got = {'target': name,
                   'refused': f'{type(exc).__name__}: {exc}', 'rows': []}
        got['seconds'] = round(time.time() - task_start, 1)
        got['_identity'] = saved.for_target(identity, name)
        got['pair_training_scope'] = 'pooled' if name == 'pooled' else 'per_target'
        for row in got['rows']:
            row['pair_training_scope'] = got['pair_training_scope']
        got = saved.sealed(got)
        saved.append(partial, got)
        results.append(got)

    if identity['inputs'] != saved.inputs(names, data_dir, rep_dir):
        raise ValueError('Classifier inputs changed during the sweep')
    complete = [r for r in results if saved.complete(
        r, saved.for_target(identity, r['target']), r['target'], folds)]

    payload = {
        'what_it_is': ('her four is-this-a-cliff classifiers, scored on '
                       'held-out pairs grouped by how many of a pair\'s two '
                       'molecules were training molecules'),
        'her_words': ("lets test these. That's what the next interactive "
                      'session shuold test, try differnet models (ideally '
                      'using the onfiugrations mentioned in papers), use the '
                      'respective datasets. This is its own sweep.'),
        'metric': 'Matthews correlation, -1 to 1, 0 is chance',
        'leakage_note': ('only the neither_seen group has no molecule shared '
                         'between a training pair and a held-out pair'),
        'axes': axes,
        'n_targets': len(names),
        'resumed': sorted(done),
        'seconds': round(time.time() - started, 1),
        'per_target': results,
        'summary': summarise(complete),
        'complete': bool(tasks) and len(complete) == len(tasks),
    }
    out = out_dir / 'cliff_classifier_sweep.json'
    saved.publish(out, payload, indent=2)

    print_comparison(payload['summary'])
    print(f'{len(names)} targets, latest session {payload["seconds"]} seconds -> {out}')
    for result in results:
        if result.get('refused'):
            print(f"REFUSED {result['target']} {result['refused']}")
        if result.get('errors'):
            print(f"{result['target']} | {len(result['errors'])} errors | "
                  f"{next(iter(result['errors'].values()))}")
    return 0 if payload['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
