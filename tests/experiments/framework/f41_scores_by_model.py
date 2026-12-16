"""Framework experiment: test scores per dataset and model from every result file the scoring scripts have written.

Reads every *.jsonl in GRID_OUT_ROOT/grid_per_series_scores and GRID_OUT_ROOT/grid_per_time_step_scores,
except smoke_ files. For each (dataset, model), over its configurations with status ok:
  - how many configurations finished;
  - the best and median test score, in the first metric of the result line's scores
    (accuracy for per-series), and the settings of the best configuration.
Then, for each (dataset, model) with errors, each distinct error message and how many configurations hit it.
Reads files only; changes nothing. Run on the login node:
  GRID_OUT_ROOT=/data/stat-ecr/scat9264/grid_out $PY f41_scores_by_model.py
"""
import os
import json
import glob
import statistics
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(os.environ.get('GRID_OUT_ROOT') or '/Volumes/seagate')


def lines(sub):
    # oldest file first, so a configuration rerun into a newer file replaces its older line
    files = sorted((f for f in glob.glob(str(ROOT / sub / '*.jsonl'))
                    if not os.path.basename(f).startswith('smoke_')), key=os.path.getmtime)
    last = {}
    for f in files:
        for line in open(f):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if 'status' not in d or 'model' not in d:
                continue
            key = d.get('config_id') or json.dumps(d.get('values') or {}, sort_keys=True)
            parts = (d.get('dataset'), d.get('task'), d['model'], key, d.get('split'), d.get('split_rule'),
                     d.get('feature_scaling'), d.get('validation_share'), d.get('fi2010_features'))
            last[json.dumps(parts, sort_keys=True, default=str)] = d
    return files, list(last.values())


MAIN = {'grid_per_series_scores': ('accuracy',),
        # the score the T script prints: balanced accuracy, or Spearman for regression (RMSE comes first there)
        'grid_per_time_step_scores': ('balanced_accuracy', 'spearman_rho')}


def first_metric(scores, sub='grid_per_series_scores'):
    if not isinstance(scores, dict):
        return None, None
    for k in MAIN[sub]:
        v = scores.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return k, float(v)
    if sub == 'grid_per_time_step_scores':   # Spearman undefined (constant predictions): no score, never RMSE
        return None, None
    for k, v in scores.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return k, float(v)
    return None, None


def main():
    for sub in ('grid_per_series_scores', 'grid_per_time_step_scores'):
        files, ds_lines = lines(sub)
        print(f'\n=== {sub}: {len(files)} files (smoke_ files left out)')
        if not ds_lines:
            continue
        groups = defaultdict(list)
        for d in ds_lines:
            groups[(str(d.get('dataset')), str(d.get('task')), d['model'])].append(d)
        print(f'\n{"dataset":12} {"task":6} {"model":40} {"configs":>7} {"ok":>4} {"metric":>10} '
              f'{"best":>7} {"median":>7}  best settings')
        for (ds, task, m), g in sorted(groups.items()):
            ok = [d for d in g if d.get('status') == 'ok']
            sc = [(first_metric(d.get('scores'), sub)[1], d) for d in ok]
            sc = [(s, d) for s, d in sc if s is not None]
            if sc:
                name = first_metric(sc[0][1].get('scores'), sub)[0]
                best_s, best_d = max(sc, key=lambda x: x[0])
                med = statistics.median(s for s, _ in sc)
                vals = json.dumps(best_d.get('values') or {}, sort_keys=True)[:120]
                print(f'{ds:12} {task:6} {m[:40]:40} {len(g):7d} {len(ok):4d} {name[:10]:>10} '
                      f'{best_s:7.4f} {med:7.4f}  {vals}')
            else:
                print(f'{ds:12} {task:6} {m[:40]:40} {len(g):7d} {len(ok):4d} {"":>10} {"no score":>7}')
        print('\n--- errors: dataset, model, configurations, message')
        for (ds, task, m), g in sorted(groups.items()):
            msgs = Counter(str(d.get('error') or d.get('note') or '')[:160]
                           for d in g if d.get('status') in ('error', 'needs_more_memory'))
            for msg, n in msgs.most_common():
                print(f'{ds:12} {m[:40]:40} {n:4d}  {msg}')


if __name__ == '__main__':
    main()
