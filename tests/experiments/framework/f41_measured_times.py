"""Framework experiment: measured fit times from every result file the scoring scripts have written.

Reads every *.jsonl in GRID_OUT_ROOT/grid_per_series_scores and GRID_OUT_ROOT/grid_per_time_step_scores,
except smoke_ files (smoke runs use a few hundred samples, so their times say nothing about full size).
Prints one row per (file, dataset, model): configurations with a line, how many finished, the GPU,
and the full-fit hours per configuration (median and largest):
  - a fit that finished: its fit_seconds;
  - a network stopped before the end: measured seconds per epoch x its configured epochs x networks
    in the ensemble (per-series: crash_estimate in f41_per_series_model_scores.py);
  - anything else stopped: "not measured".
Reads files only; changes nothing. Run on the login node:
  $PY f41_measured_times.py
"""
import os
import sys
import json
import glob
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(os.environ.get('GRID_OUT_ROOT') or '/Volumes/seagate')
sys.path.insert(0, str(Path(__file__).resolve().parent))


def per_series_hours(d):
    import f41_per_series_model_scores as ps
    try:
        return ps.crash_estimate(d['model'], d.get('values') or {}, d)[2]
    except Exception:
        return None


def per_time_step_hours(d):
    if d.get('status') == 'ok' and d.get('fit_seconds') is not None:
        return d['fit_seconds'] / 3600
    spe = d.get('sec_per_epoch')
    ep = (d.get('values') or {}).get('epochs')
    if isinstance(ep, dict):
        ep = ep.get('max')
    if spe and isinstance(ep, (int, float)):
        return spe * ep * (d.get('values') or {}).get('networks in ensemble', 1) / 3600
    return None


def main():
    for sub, est in (('grid_per_series_scores', per_series_hours),
                     ('grid_per_time_step_scores', per_time_step_hours)):
        files = sorted(f for f in glob.glob(str(ROOT / sub / '*.jsonl'))
                       if not os.path.basename(f).startswith('smoke_'))
        print(f'\n=== {sub}: {len(files)} files (smoke_ files left out)')
        for f in files:
            last = {}
            gpu = set()
            for line in open(f):
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if 'status' not in d or 'model' not in d:
                    if isinstance(d.get('versions'), dict) and d['versions'].get('gpu'):
                        gpu.add(str(d['versions']['gpu']))
                    continue
                last[(d.get('dataset'), d.get('task'), d['model'], d.get('config_id'))] = d
            rows = defaultdict(list)
            for (ds, _t, m, _c), d in last.items():
                rows[(ds, m)].append(d)
            print(f'\n-- {os.path.basename(f)}  GPU: {", ".join(sorted(gpu)) or "not recorded"}')
            print(f'{"dataset":24} {"model":44} {"configs":>7} {"ok":>4} {"stopped":>7} {"error":>5} '
                  f'{"hours median":>12} {"hours max":>10}')
            for (ds, m), ds_rows in sorted(rows.items(), key=lambda x: (str(x[0][0]), x[0][1])):
                st = [d.get('status') for d in ds_rows]
                h = [x for x in (est(d) for d in ds_rows) if x is not None]
                med = f'{statistics.median(h):.3g}' if h else 'not measured'
                mx = f'{max(h):.3g}' if h else ''
                print(f'{str(ds):24} {m[:44]:44} {len(ds_rows):7d} {st.count("ok"):4d} '
                      f'{sum(s in ("exceeded_time_box", "killed_at_time_box") for s in st):7d} '
                      f'{st.count("error"):5d} {med:>12} {mx:>10}')


if __name__ == '__main__':
    main()
