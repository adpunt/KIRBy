#!/usr/bin/env python3
"""Which two downstream models the 30 MoleculeACE targets are searched with.

HER SENTENCE THIS ANSWERS. 2026-12-16: "Neither you nor I can answer this
question, that requires testing. Local should be fine. dnn, svm, rf, and
lightgbm for each of the 30, see which are the best two, but also track timing.
if SVM has a 0.0001 gain and takes 20x as long, don't pick it" and "But it is
essential that I kkonw which models work for each".

WHY THE SETTING IS EMPTY. Every dataset of hers has two downstream models
recorded in tests/experiments/decided_grid.json, chosen from that dataset's own
search results. The 30 MoleculeACE targets never had such a search, so no row
exists for them and `moleculeace_models` in CLIFF_SETTINGS.json is null. The
cliff code refuses to start without two names (decided_grid.moleculeace_models
requires exactly two different ones).

ONE ROW IS one target and one model: its score on each outer fold, the mean and
the spread of those fold scores, and the seconds one fit took. No mean across
targets -- her standing rule, and the point here is which models work for EACH
target.

NOTHING IS SEARCHED. This fits each model on ONE fixed representation so the
comparison is model against model and nothing else. A hybrid search would change
the features per model and the comparison would not be of models. The
representation is ecfp4, the one space every MoleculeACE paper reports on.

THE FOLDS ARE HERS. kirby.find_best_hybrid.nested_cv_outer_folds over the npz's
own Bemis-Murcko scaffold groups, DEFAULT_N_FOLDS, seed 42 -- the same split the
rest of the suite uses. MoleculeACE's shipped `split` column is not used: this
lab does not use published or random splits.

THE METRIC is RMSE on pActivity, lower better, with Spearman beside it. Both are
printed per fold so the spread is visible; there is no significance test.

DECIDES NOTHING. The output is a table. The two names go into
CLIFF_SETTINGS.json only after she reads it and says which two.

    python tests/experiments/cliffs/moleculeace_model_choice.py \
        --rep-dir /Volumes/seagate/moleculeace_reps \
        --output /Volumes/seagate/moleculeace_model_choice
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

#: The four she named, 2026-12-16.
MODELS = ('dnn', 'svm', 'rf', 'lightgbm')

#: The one representation every model is fitted on. Fixed so the comparison is
#: of models; see the module note.
REPRESENTATION = 'ecfp4'

SEED = 42


def _fit_predict(name, x_train, y_train, x_test):
    """One model fitted once. Returns (predictions, fit seconds)."""
    from kirby.find_best_hybrid import DEFAULT_MODELS
    spec = DEFAULT_MODELS.get(name)
    if spec is None or 'regressor' not in spec:
        raise SystemExit(f'{name!r} has no regressor in DEFAULT_MODELS')
    est = spec['regressor']()
    t0 = time.time()
    est.fit(x_train, y_train)
    secs = time.time() - t0
    return np.asarray(est.predict(x_test), dtype=float), secs


def _scores(y_true, y_pred):
    from scipy.stats import spearmanr
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    rho = spearmanr(y_true, y_pred).correlation
    return rmse, (float(rho) if np.isfinite(rho) else float('nan'))


def run_target(path, models=MODELS, representation=REPRESENTATION, verbose=True):
    """Every model on one target. Returns one record, or None if it is unusable."""
    from kirby.find_best_hybrid import nested_cv_outer_folds, DEFAULT_N_FOLDS
    d = np.load(path, allow_pickle=True)
    if representation not in d.files:
        print(f'  skip {path.name}: no {representation}')
        return None
    x = np.asarray(d[representation], dtype=np.float32)
    y = np.asarray(d['y'], dtype=float)
    groups = np.asarray(d['groups'])
    target = path.stem[len('sim_'):] if path.stem.startswith('sim_') else path.stem

    folds = nested_cv_outer_folds({representation: x}, y, groups,
                                  DEFAULT_N_FOLDS, SEED, 'regression')
    rec = {'target': target, 'n_molecules': int(len(y)),
           'n_scaffold_groups': int(len(set(groups.tolist()))),
           'representation': representation, 'n_features': int(x.shape[1]),
           'n_folds': len(folds), 'models': {}}
    if verbose:
        print(f'\n{target}: {len(y)} molecules, {rec["n_scaffold_groups"]} scaffold '
              f'groups, {len(folds)} folds')

    for name in models:
        rmses, rhos, secs = [], [], []
        failed = None
        for train_idx, test_idx in folds:
            try:
                pred, s = _fit_predict(name, x[train_idx], y[train_idx], x[test_idx])
            except Exception as exc:                      # one model failing is a
                failed = f'{type(exc).__name__}: {exc}'   # finding, not a stop
                break
            r, rho = _scores(y[test_idx], pred)
            rmses.append(r); rhos.append(rho); secs.append(s)
        if failed:
            rec['models'][name] = {'failed': failed}
            if verbose:
                print(f'  {name:9s} FAILED  {failed}')
            continue
        rec['models'][name] = {
            'rmse_folds': rmses, 'rmse_mean': float(np.mean(rmses)),
            'rmse_spread': [float(min(rmses)), float(max(rmses))],
            'spearman_folds': rhos, 'spearman_mean': float(np.nanmean(rhos)),
            'seconds_per_fit': secs,
            'seconds_median': float(np.median(secs)),
            'seconds_total': float(np.sum(secs)),
        }
        if verbose:
            print(f'  {name:9s} rmse {np.mean(rmses):.4f} '
                  f'({min(rmses):.4f}-{max(rmses):.4f})  '
                  f'spearman {np.nanmean(rhos):.4f}  '
                  f'{np.median(secs):.2f} s/fit')
    return rec


def report(records, out=sys.stdout):
    """Per target, then the two tallies she needs to pick two names."""
    w = out.write
    w('\nONE ROW IS one target and one model. rmse is on pActivity, lower is\n'
      'better. s/fit is the median seconds of one fold\'s fit. No mean across\n'
      'targets.\n\n')
    w(f'{"target":22s} {"model":9s} {"rmse":>8s} {"rmse range":>17s} '
      f'{"spearman":>9s} {"s/fit":>8s}\n')
    for rec in records:
        for name, m in rec['models'].items():
            if 'failed' in m:
                w(f'{rec["target"]:22s} {name:9s} {"FAILED":>8s} {m["failed"][:40]}\n')
                continue
            lo, hi = m['rmse_spread']
            w(f'{rec["target"]:22s} {name:9s} {m["rmse_mean"]:8.4f} '
              f'{lo:7.4f}-{hi:7.4f}   {m["spearman_mean"]:9.4f} '
              f'{m["seconds_median"]:8.2f}\n')

    # How often each model is best, and second best, on its own target.
    first, second = {}, {}
    for rec in records:
        ranked = sorted(((m['rmse_mean'], n) for n, m in rec['models'].items()
                         if 'failed' not in m))
        if len(ranked) >= 1:
            first[ranked[0][1]] = first.get(ranked[0][1], 0) + 1
        if len(ranked) >= 2:
            second[ranked[1][1]] = second.get(ranked[1][1], 0) + 1
    w(f'\nTargets where each model has the lowest rmse, out of {len(records)}:\n')
    for name in MODELS:
        w(f'  {name:9s} best on {first.get(name, 0):2d}, '
          f'second on {second.get(name, 0):2d}\n')

    # What the slowest model buys. Her sentence: a 0.0001 gain for 20x the time
    # is not worth taking, so the gain and the time ratio sit side by side.
    w('\nWhat the slower models buy, per target: rmse gained over the fastest\n'
      'model on that target, against how many times longer one fit took.\n\n')
    w(f'{"target":22s} {"fastest":9s} {"model":9s} {"rmse gain":>10s} {"times slower":>13s}\n')
    for rec in records:
        ok = {n: m for n, m in rec['models'].items() if 'failed' not in m}
        if len(ok) < 2:
            continue
        fastest = min(ok, key=lambda n: ok[n]['seconds_median'])
        base_t = ok[fastest]['seconds_median'] or float('nan')
        base_r = ok[fastest]['rmse_mean']
        for name, m in sorted(ok.items(), key=lambda kv: kv[1]['seconds_median']):
            if name == fastest:
                continue
            w(f'{rec["target"]:22s} {fastest:9s} {name:9s} '
              f'{base_r - m["rmse_mean"]:10.4f} '
              f'{m["seconds_median"] / base_t:13.1f}\n')
    w('\nNo two names are chosen here. Adelaide reads this and says which two.\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rep-dir', required=True,
                    help='the folder build_moleculeace.py wrote sim_<TARGET>.npz into')
    ap.add_argument('--output', required=True, help='folder for the json and the report')
    ap.add_argument('--targets', default=None, help='comma-separated, for a check run')
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--representation', default=REPRESENTATION)
    a = ap.parse_args(argv)

    paths = sorted(Path(a.rep_dir).glob('sim_*.npz'))
    if a.targets:
        want = {t.strip() for t in a.targets.split(',') if t.strip()}
        paths = [p for p in paths if p.stem[len('sim_'):] in want]
    if not paths:
        raise SystemExit(f'no sim_*.npz in {a.rep_dir}')
    models = tuple(m.strip() for m in a.models.split(',') if m.strip())
    print(f'{len(paths)} target(s), models {models}, representation '
          f'{a.representation}')

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    partial = out / 'moleculeace_model_choice.partial.jsonl'

    records = []
    with open(partial, 'a') as fh:
        for p in paths:
            rec = run_target(p, models, a.representation)
            if rec is None:
                continue
            records.append(rec)
            fh.write(json.dumps(rec) + '\n')
            fh.flush()

    (out / 'moleculeace_model_choice.json').write_text(
        json.dumps({'representation': a.representation, 'models': list(models),
                    'seed': SEED, 'n_targets': len(records),
                    'records': records}, indent=1) + '\n')
    with open(out / 'moleculeace_model_choice.txt', 'w') as fh:
        report(records, fh)
    report(records)
    print(f'\nwritten to {out}')


if __name__ == '__main__':
    main()
