#!/usr/bin/env python3
"""f43 -- how the kinds of training-label FLIP differ from each other.

The classification sibling of f37_label_damage_map.py. f37 answered the same
question for regression and made the cut from fourteen conditions to six; it
raises on any task type but regression (f37_label_damage_map.py:109), so the
classification conditions have never been screened and all six still run at all
six flip rates.

Adelaide, 2026-12-16: "oh yes there should be similar cuts for classification".

This damages the TRAINING labels of one fold with every classification flip
condition, at one flip rate and clean, fits a few fixed (model, representation)
pairs and keeps the held-out score and the held-out predictions. Held-out labels
are never touched.

NO HYBRID SEARCH, no representation search. Only loaders, the injectors and
plain model fits, the same guard f36 and f37 carry.

WHAT IT DECIDES. One open setting: which of the classification flip conditions
are different enough from each other to keep. Candidate values are the seven
conditions below; the number that separates them is the held-out AUROC drop from
clean at the top flip rate, against the spread between repetitions of the same
condition. That is the rule f37 used for regression, and it is applied here, not
decided here: f43 writes the rows, and the cut is Adelaide's.

CONDITIONS (7). The six in kirby.noise_spec.CLASSIFICATION_STRATEGIES, plus
`grouped_flip`, the grouped condition built 2026-12-16 after "grouped flip
probably should be built" (Adelaide, 2026-12-16). `uniform` is the reference
every other condition is compared against, exactly as gaussian was in f37.

THE FLIP RATE AND THE FAMILY SHARE MOVE TOGETHER. A grouped flip mislabels whole
scaffold families toward one class, so only the labels in a chosen family that
are not already that class can move. Its ceiling is about half the share of
molecules the chosen families cover, and a flip has no magnitude to raise in its
place. Measured 2026-12-16 on 878 molecules in 60 families: families covering
0.2 of the molecules reach a flip rate of about 0.05, 0.5 reach about 0.20, and
0.9 reach about 0.40. Adelaide, 2026-12-16, asked "should I test multiple? or is
half of families enough?" and then "okay then half": GROUP_FRACTION is 0.5 and
TOP_LEVEL is 0.20, the highest rate half the families reach. Both are arguments,
not constants, so a later run can move them without editing this file.

Output, per dataset:
  <output>/f43_flip_damage_map/<dataset>/rows*.jsonl  one row per fit
  <output>/f43_flip_damage_map/<dataset>/folds.json   held-out positions per fold
With --slice K/N the rows go to rows_slice<K>of<N>.jsonl instead.
A rerun skips every row already on disk, in any of those files.

Usage:
  KIRBY_LGBM_THREADS=1 python f43_flip_damage_map.py herg --output <dir> \
      [--slice K/N] [--conditions a,b] [--pairs lightgbm:ecfp4,...] \
      [--level 0.20] [--group-fraction 0.5] [--folds 0] [--draws 3]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, '..', '..', '..', 'src'),
           os.path.join(_HERE, '..', '..'), os.path.join(_HERE, '..'),
           os.path.join(_HERE, '..', 'noise')):
    sys.path.insert(0, _p)

EXP_ID = 'f43_flip_damage_map'

# The split the real classification runs make. Only FOLDS of it are fitted, so a
# screen on fold 0 sits on the same split a five-fold run would use and its rows
# stay comparable with that run's fold 0.
N_FOLDS = 5
FOLDS = (0,)

# Three realisations of the same condition at the same rate. This axis is what
# the cut is judged against: a condition counts as different from `uniform` only
# when its AUROC-drop gap to `uniform` beats the spread between two repetitions
# of itself. With one repetition there is nothing to judge against.
DRAWS = (0, 1, 2)

TOP_LEVEL = 0.20        # share of training labels flipped, the highest rate
GROUP_FRACTION = 0.5    # share of molecules whose family a grouped flip mislabels
REFERENCE_CONDITION = 'uniform'

# Two models, four representations. No `base_1`, `base_2`, `hybrid` or
# `hybrid__general2`: those are outputs of the hybrid search, and this experiment
# runs no search.
PAIRS = (('lightgbm', 'ecfp4'), ('xgboost', 'ecfp4'),
         ('lightgbm', 'pdv'), ('xgboost', 'pdv'),
         ('lightgbm', 'mhg_gnn'), ('xgboost', 'mhg_gnn'),
         ('lightgbm', 'graph_kernel'), ('xgboost', 'graph_kernel'))


def conditions():
    """The seven flip conditions, `uniform` first so it is injected first."""
    from kirby.noise_spec import ALL_CLASSIFICATION_STRATEGIES
    rest = [c for c in ALL_CLASSIFICATION_STRATEGIES
            if c != REFERENCE_CONDITION]
    return [REFERENCE_CONDITION] + rest


def _key(r):
    return json.dumps([r['model'], r['rep'], r['condition'], r['level'],
                       r['draw'], r['fold']])


def _done(out_dir):
    """Keys of every row in rows.jsonl and rows_slice*.jsonl of this dataset."""
    import glob
    out = set()
    for path in glob.glob(os.path.join(out_dir, 'rows*.jsonl')):
        with open(path) as fh:
            for line in fh:
                try:
                    out.add(_key(json.loads(line)))
                except (ValueError, KeyError):
                    continue            # last line cut off by a kill
    return out


def _append(path, row):
    with open(path, 'a') as fh:
        fh.write(json.dumps(row) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


def reachable(labels, groups, group_fraction, draw=0):
    """The largest share of `labels` a grouped flip can move, at probability 1.

    Checked before any fit, because a flip rate above it raises rather than
    delivering less: at a family share of 0.2 the ceiling is about 0.09 of the
    training labels, so every rate from 0.10 up stops the run.
    """
    from noiseInject import NoiseInjectorClassification
    y = np.asarray(labels).ravel()
    if not np.issubdtype(y.dtype, np.integer):
        y = y.astype(int)
    inj = NoiseInjectorClassification(strategy='grouped_flip',
                                      random_state=int(draw),
                                      selection_state=int(draw))
    return float(inj.reachable_flip_rate(
        y, groups=np.asarray(groups).ravel(),
        group_fraction=float(group_fraction)))


def run(data, dataset, output, slice_=None, conds=None, pairs=None,
        level=TOP_LEVEL, group_fraction=GROUP_FRACTION, folds=FOLDS,
        draws=DRAWS):
    from sklearn.preprocessing import StandardScaler
    import _shared as sh
    import dataset_policy as dp
    from experiments.noise import noise_helpers as nh

    if data.get('task_type') != 'classification':
        raise SystemExit(f'f43 is classification only; {dataset} is '
                         f'{data.get("task_type")}. Regression is f37.')

    labels = np.asarray(data['labels']).ravel()
    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(int)
    reps = data['reps']
    metric_name, metric_fn, lower_is_better = sh.get_domain_metric(data)
    noise_groups = dp.noise_groups_for(data)[0]
    if noise_groups is None:
        raise SystemExit(
            f'f43 needs one scaffold-group id per molecule and {dataset} has '
            f'none; `grouped_flip` mislabels whole families and cannot run '
            f'without them.')
    splits = list(sh.cv_split(data['groups'], N_FOLDS, reps[PAIRS[0][1]],
                              labels, task_type='classification'))

    wanted = [c for c in conditions() if not conds or c in conds]
    pairs = tuple(pairs) if pairs else PAIRS
    folds = tuple(int(f) for f in folds)
    draws = tuple(int(d) for d in draws)

    # The ceiling, before any fit: a rate above it raises inside the injector
    # after the data are loaded and the representations built.
    if 'grouped_flip' in wanted:
        for f in folds:
            tr = np.asarray(splits[f][0])
            for d in draws:
                ceil = reachable(labels[tr], noise_groups[tr],
                                 group_fraction, draw=d)
                print(f'[f43 {dataset}] fold{f} d{d}: families covering '
                      f'{group_fraction} of the molecules can flip at most '
                      f'{ceil:.4f} of the {len(tr)} training labels; '
                      f'the rate asked for is {level:.4f}', flush=True)
                if level > ceil:
                    raise SystemExit(
                        f'f43 {dataset} fold{f} d{d}: a grouped flip can move at '
                        f'most {ceil:.4f} of the training labels at a family '
                        f'share of {group_fraction}, and the rate asked for is '
                        f'{level:.4f}. Raise --group-fraction or lower --level; '
                        f'both are the author\'s to choose.')

    out_dir = os.path.join(output, EXP_ID, dataset)
    os.makedirs(out_dir, exist_ok=True)
    rows_path = os.path.join(
        out_dir, 'rows.jsonl' if not slice_ else
        f"rows_slice{slice_.replace('/', 'of')}.jsonl")
    folds_path = os.path.join(out_dir, 'folds.json')
    if not os.path.exists(folds_path):
        with open(folds_path, 'w') as fh:
            json.dump({'val_idx': [np.asarray(v).tolist() for _, v in splits],
                       'train_idx': [np.asarray(t).tolist() for t, _ in splits]},
                      fh)
    done = _done(out_dir)

    # One unit per (fold, condition, draw), plus one clean unit per fold. Each
    # unit fits every pair, so the damage is built once per unit. Clean carries
    # no condition and no draw: the labels as delivered are the same vector
    # whichever condition would have been asked for.
    units = [(f, 'clean', 0.0, 0) for f in folds]
    for f in folds:
        for c in wanted:
            for d in draws:
                units.append((f, c, float(level), d))
    if slice_:
        k, n = (int(x) for x in slice_.split('/'))
        units = units[k::n]

    params = (('group_fraction', float(group_fraction)),)
    scalers = {}
    factories = {}
    t_start = time.time()
    for ui, (fold, cond, lvl, draw) in enumerate(units):
        todo = [(m, r) for m, r in pairs if _key(
            {'model': m, 'rep': r, 'condition': cond, 'level': lvl,
             'draw': draw, 'fold': fold}) not in done]
        if not todo:
            continue
        tr, va = np.asarray(splits[fold][0]), np.asarray(splits[fold][1])
        prov = {}
        moved = 0
        if cond == 'clean':
            y_tr = labels[tr].copy()
        else:
            y_tr, mask, prov = nh.inject_condition(
                data, dataset, cond, lvl, draw, train_idx=tr,
                groups=noise_groups,
                params=params if cond == 'grouped_flip' else ())
            y_tr = np.asarray(y_tr)
            moved = int(np.asarray(mask).sum())
        y_va = labels[va]
        for m, r in todo:
            if (r, fold) not in scalers:
                sc = StandardScaler()
                X = np.asarray(reps[r], dtype=np.float64)
                scalers[(r, fold)] = (sc.fit_transform(X[tr]),
                                      sc.transform(X[va]))
            Xt, Xv = scalers[(r, fold)]
            if m not in factories:
                factories[m] = sh.get_model_factories(
                    [m], 'classification', len(labels))[m]
            t0 = time.time()
            err = None
            p = None
            try:
                model = factories[m]()
                model.fit(Xt, y_tr)
                # AUROC needs a score, not a class. predict_proba where the
                # model has it, decision_function otherwise, and the plain
                # prediction last, which costs AUROC its resolution and is
                # recorded in `score_source` so a row of that kind is visible.
                if hasattr(model, 'predict_proba'):
                    pp = np.asarray(model.predict_proba(Xv), dtype=float)
                    p = pp[:, 1] if pp.ndim == 2 and pp.shape[1] == 2 else pp
                    src = 'predict_proba'
                elif hasattr(model, 'decision_function'):
                    p = np.asarray(model.decision_function(Xv), dtype=float)
                    src = 'decision_function'
                else:
                    p = np.asarray(model.predict(Xv), dtype=float)
                    src = 'predict'
                score = float(metric_fn(y_va, p))
            except Exception as exc:
                score, err, src = float('nan'), f'{type(exc).__name__}: {exc}', None
            row = {'dataset': dataset, 'model': m, 'rep': r, 'condition': cond,
                   'level': lvl, 'draw': draw, 'fold': fold,
                   'metric': metric_name,
                   'lower_is_better': bool(lower_is_better),
                   'score': score, 'score_source': src,
                   'seconds': round(time.time() - t0, 2),
                   'n_train': int(len(tr)), 'n_val': int(len(va)),
                   'n_train_labels_moved': moved,
                   'group_fraction': (float(group_fraction)
                                      if cond == 'grouped_flip' else None),
                   'level_unit': prov.get('level_unit'),
                   'preds': (None if p is None or err else
                             [round(float(x), 5) for x in np.ravel(p)]),
                   'error': err}
            _append(rows_path, row)
            done.add(_key(row))
        print(f'[f43 {dataset}] unit {ui + 1}/{len(units)} fold{fold} {cond} '
              f'{lvl} d{draw}  {moved} of {len(tr)} training labels moved  '
              f'elapsed {time.time() - t_start:.0f}s', flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser(description='f43 on one dataset')
    ap.add_argument('dataset')
    ap.add_argument('--output', required=True)
    ap.add_argument('--slice', default=None, help='K/N: every Nth unit from K')
    ap.add_argument('--conditions', default=None)
    ap.add_argument('--pairs', default=None, help='model:rep,model:rep')
    ap.add_argument('--level', type=float, default=TOP_LEVEL,
                    help='share of training labels flipped')
    ap.add_argument('--group-fraction', type=float, default=GROUP_FRACTION,
                    help='share of molecules a grouped flip mislabels')
    ap.add_argument('--folds', default=','.join(str(f) for f in FOLDS))
    ap.add_argument('--draws', type=int, default=len(DRAWS))
    args = ap.parse_args()
    # NEVER A SEARCH (same guard as f36 and f37).
    os.environ['KIRBY_NO_COLD_SEARCH'] = '1.0'
    os.environ['KIRBY_COLD_SEARCH_MAX_CONFIGS'] = '0'
    from experiments.noise.noise_helpers import load_noise_data
    data, _ = load_noise_data(args.dataset)
    pairs = ([tuple(p.split(':')) for p in args.pairs.split(',')]
             if args.pairs else None)
    run(data, args.dataset, args.output, args.slice,
        args.conditions.split(',') if args.conditions else None, pairs,
        level=args.level, group_fraction=args.group_fraction,
        folds=[int(f) for f in args.folds.split(',')],
        draws=tuple(range(args.draws)))


if __name__ == '__main__':
    main()
