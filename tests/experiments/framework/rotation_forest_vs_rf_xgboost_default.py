#!/usr/bin/env python3
"""Simple test: rotation forest vs rf and xgboost, fold 0 only, 2 reps per dataset.

Fold 0 of f29's own 5-fold split (seed 42). rf and xgboost from DEFAULT_MODELS.
Rotation forest: aeon 1.3.0 RotationForestRegressor, 100 and 200 trees,
random_state=42, aeon defaults otherwise. f29's _prep and _fit_score are used.
One line per fit is appended to OUT_FILE.
"""
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import f29_model_and_tuning_survey as f29   # sets KIRBY_CACHE_DIR, sys.path

import numpy as np
from kirby import find_best_hybrid as fbh

# Two reps per dataset: the two best under rf in the old f29 files.
REPS = {
    'caco2':                  ['pdv', 'graph_kernel'],
    'logd':                   ['mhg_gnn', 'mordred'],
    'buchwald_hartwig':       ['cgr_morgan', 'diff_avalon'],
    'flab_expression_koenig': ['prot_t5', 'saprot'],
}
MODELS = ['rf', 'xgboost', 'rotation_forest_100']
FOLD = 0
OUT_FILE = Path('/Volumes/seagate/kirby_results/rotation_forest_vs_rf_xgboost/'
                'fold0_two_reps.jsonl')


def _rotf(n):
    def make():
        from aeon.regression.sklearn import RotationForestRegressor
        return RotationForestRegressor(n_estimators=n, random_state=42)
    return make


for _n in (100, 200):
    fbh.DEFAULT_MODELS[f'rotation_forest_{_n}'] = {
        'regressor': _rotf(_n), 'classifier': None, 'tier': 'off'}


def main():
    from experiments._shared import load_data, cv_split
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT_FILE.exists():
        for line in open(OUT_FILE):
            r = json.loads(line)
            done.add((r['dataset'], r['rep'], r['model']))
    for ds, reps in REPS.items():
        data = load_data(ds)
        y = np.asarray(data['labels'])
        groups = np.asarray(data['groups'])
        splits = list(cv_split(groups, f29.N_OUTER_FOLDS,
                               next(iter(data['reps'].values())), y,
                               seed=f29.SEED, task_type=data['task_type']))
        tr, va = splits[FOLD]
        metric = f29.DATASETS[ds]
        metric_fn, _ = f29._metric_fn(metric)
        for rep in reps:
            X = data['reps'][rep]
            Xtr, Xva = f29._prep(X[tr], X[va])
            for m in MODELS:
                if (ds, rep, m) in done:
                    continue
                model = f29._make_model(m, data['task_type'], len(y))
                s, secs, err = f29._fit_score(model, Xtr, y[tr], Xva, y[va],
                                              metric_fn, groups=groups[tr])
                row = {'dataset': ds, 'rep': rep, 'n_features': int(X.shape[1]),
                       'n_train': int(len(tr)), 'fold': FOLD, 'model': m,
                       'metric': metric, 'score': s, 'seconds_per_fit': secs,
                       'error': err}
                with open(OUT_FILE, 'a') as f:
                    f.write(json.dumps(row) + '\n')
                print(f'{ds:<24} {rep:<14} {X.shape[1]:>5} features  {m:<20} '
                      f'{metric}={s:.4f}  {secs:.1f}s' + (f'  ERR {err}' if err else ''),
                      flush=True)


if __name__ == '__main__':
    main()
