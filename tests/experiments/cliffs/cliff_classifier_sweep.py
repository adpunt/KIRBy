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


def _rows_for_fold(target, fold_i, train_idx, val_idx, data, pairs, blocks,
                   axes, reps_wanted, order_key, verbose):
    """Every classifier's rows on one fold of one target."""
    rows, errors = [], {}
    n_molecules = len(data['smiles'])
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
                    return
                try:
                    predictions = np.asarray(score_of(test))
                except Exception as exc:
                    errors[f'fold{fold_i}|cutoff{cutoff}|{rule}|{kind}|'
                           f'{model}|{representation}|{pair_input}'] = (
                               f'{type(exc).__name__}: {exc}')
                    return
                for group_name, group_mask in held_out.items():
                    sel = group_mask & kept
                    if not sel.any():
                        continue
                    y_true = label[sel]
                    y_score = predictions[group_mask[test]]
                    for scored, metrics in _target_scores(
                            target, data, pairs['i'][sel], y_true, y_score, threshold):
                        rows.append({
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

            # ---- the matched molecular pair kernel -------------------------
            if 'mmp_kernel' in axes['pair_classifier_kinds']:
                train_blocks = {k: v[fit_mask] for k, v in blocks.items()}
                chosen_c = {}

                def kernel_scores(sel, _tb=train_blocks, _c=chosen_c):
                    test_blocks = {k: v[sel] for k, v in blocks.items()}
                    got, picked = CC.fit_mmp_kernel_svm(_tb, test_blocks,
                                                        y_fit)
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
                        vectors = CC.pair_vectors(X, pairs, how,
                                                  order_key=order_key)
                        V_fit = vectors[fit_mask]
                        for model_name in axes['pair_vector_models']:
                            def vector_scores(sel, _v=vectors, _vf=V_fit,
                                              _m=model_name):
                                return CC.fit_pair_vector_model(
                                    _m, _vf, y_fit, _v[sel])
                            record('pair_vector', model_name, rep_name, how,
                                   vector_scores, 0.5)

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
                    try:
                        got = CC.fit_pair_vector_model(
                            model_name, X[train_idx], y_tr, X[val_idx])
                    except Exception as exc:
                        errors[f'fold{fold_i}|per_molecule|{model_name}|'
                               f'{rep_name}'] = f'{type(exc).__name__}: {exc}'
                        continue
                    for scored, metrics in _target_scores(
                            target, data, val_idx, theirs[val_idx], got, 0.5):
                        rows.append({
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

    if verbose:
        best = max((r for r in rows
                    if r['held_out_group'] == 'neither_seen'
                    and r.get('matthews_correlation') is not None),
                   key=lambda r: r['matthews_correlation'], default=None)
        line = f'    fold {fold_i}: {len(rows)} rows'
        if best is not None:
            line += (f', best on pairs with neither molecule seen: '
                     f'{best["classifier_kind"]}/{best["model"]}/'
                     f'{best["representation"]} '
                     f'{best["matthews_correlation"]:.4f}')
        print(line, flush=True)
    return rows, errors


def _fold_result(checkpoint, target, fold, *args):
    if checkpoint is None:
        return _rows_for_fold(target, fold, *args)
    directory, identity = checkpoint
    path = directory / f'cliff_classifier_sweep.{target}.fold{fold}.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['_identity'] == identity:
            return saved['rows'], saved['errors']
    rows, errors = _rows_for_fold(target, fold, *args)
    temp = path.with_suffix('.writing')
    temp.write_text(json.dumps(dict(_identity=identity, rows=rows, errors=errors)))
    temp.replace(path)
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
    blocks = (_fragment_blocks(pairs)
              if 'mmp_kernel' in axes['pair_classifier_kinds'] else None)
    order_key = _canonical_order(data['smiles'])
    folds = MA.scaffold_folds(data['reps'], data['y'], data['groups'])

    rows, errors = [], {}
    if verbose:
        print(f'    {len(pairs["i"])} pairs over '
              f'{pairs["n_molecules_paired"]} molecules', flush=True)
    for fold_i, train_idx, val_idx in folds:
        got, bad = _fold_result(checkpoint, name, fold_i, train_idx, val_idx, data,
                                  pairs, blocks, axes, reps, order_key,
                                  verbose)
        rows.extend(got)
        errors.update(bad)

    return {'target': name, 'n_molecules': len(data['smiles']),
            'n_pairs': int(len(pairs['i'])),
            'n_molecules_paired': int(pairs['n_molecules_paired']),
            'representations': reps, 'rows': rows, 'errors': errors,
            'seconds': round(time.time() - started, 1)}


def run_pooled(names, data_dir, rep_dir, axes, reps_wanted, verbose, checkpoint=None):
    """Fit on pairs from all targets. No pair crosses a target boundary."""
    datasets = [_load_target(n, data_dir, rep_dir) for n in names]
    for dataset in datasets:
        if 'refused' in dataset:
            raise ValueError(dataset['refused'])
    reps = reps_wanted or sorted(set.union(*(set(d['reps']) for d in datasets)))
    combined = {'smiles': [s for d in datasets for s in d['smiles']],
                'reps': {key: np.concatenate([d['reps'][key] for d in datasets])
                         for key in reps}}
    combined['target_names'] = np.repeat(names, [len(d['y']) for d in datasets])
    for key in ('y', 'theirs'):
        combined[key] = np.concatenate([d[key] for d in datasets])
    order = _canonical_order(combined['smiles'])
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles as scaffold
    folds = MA.scaffold_folds(combined['reps'], combined['y'], np.asarray([scaffold(s) for s in order]))
    parts = []
    offset = 0
    for d in datasets:
        part = CP.build_pairs(d['smiles'], d['y'])
        part['i'] += offset
        part['j'] += offset
        parts.append(part)
        offset += len(d['smiles'])
    pairs = {k: np.concatenate([p[k] for p in parts])
             for k in ('i', 'j', 'delta', 'core', 'sub_i', 'sub_j')}
    blocks = (_fragment_blocks(pairs)
              if 'mmp_kernel' in axes['pair_classifier_kinds'] else None)
    rows, errors = [], {}
    for i, train, test in folds:
        got, bad = _fold_result(checkpoint, 'pooled', i, train, test, combined, pairs,
                                  blocks, axes, reps, order, verbose)
        rows.extend(got)
        errors.update(bad)
    return {'target': 'pooled', 'targets': names, 'rows': rows, 'errors': errors}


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
    a = ap.parse_args(argv)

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

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / 'cliff_classifier_sweep.partial.jsonl'

    print(f'{len(names)} target(s), classifiers '
          f'{axes["pair_classifier_kinds"]}, cutoffs '
          f'{axes["pair_potency_cutoffs"]} log units, label rules '
          f'{axes["pair_label_rules"]}', flush=True)

    identity = dict(axes=axes, targets=names, representations=reps_wanted)
    if os.environ.get('KIRBY_PAPER3_SMOKE') == '1':
        identity['smoke'] = True
    done = {}
    for got in read_attempts(partial):
        if got.get('_identity') != identity or not got.get('rows') or got.get('refused'):
            continue
        # Earlier combined fits lost the target name before scoring.
        if got['target'] == 'pooled' and any(r['target'] == 'pooled' for r in got['rows']):
            continue
        if 'smoke' not in identity and {r['fold'] for r in got['rows']} == {0}:
            continue
        done[got['target']] = got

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
                got = run_pooled(names, data_dir, rep_dir, axes, reps_wanted, not a.quiet, checkpoint)
            else:
                got = run_target(name, data_dir, rep_dir, axes, reps_wanted,
                                 verbose=not a.quiet, checkpoint=checkpoint)
        except Exception as exc:
            got = {'target': name,
                   'refused': f'{type(exc).__name__}: {exc}', 'rows': []}
        got['seconds'] = round(time.time() - task_start, 1)
        got['_identity'] = identity
        got['pair_training_scope'] = 'pooled' if name == 'pooled' else 'per_target'
        for row in got['rows']:
            row['pair_training_scope'] = got['pair_training_scope']
        results.append(got)
        # Separate a new record from a previous write interrupted by Slurm.
        if partial.exists() and partial.stat().st_size:
            with partial.open('rb+') as handle:
                handle.seek(-1, 2)
                if handle.read(1) != b'\n':
                    handle.write(b'\n')
        with partial.open('a') as handle:
            handle.write(json.dumps(got) + '\n')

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
        'summary': summarise(results),
    }
    out = out_dir / 'cliff_classifier_sweep.json'
    out.write_text(json.dumps(payload, indent=2))

    print_comparison(payload['summary'])
    print(f'{len(names)} targets, latest session {payload["seconds"]} seconds -> {out}')
    for result in results:
        if result.get('refused'):
            print(f"REFUSED {result['target']} {result['refused']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
