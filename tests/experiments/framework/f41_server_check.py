"""Check that the three grid scripts can run on this machine.

f41_per_series_model_scores.py, f41_per_time_step_model_scores.py and
f41_transform_to_vector_scores.py read their inputs under GRID_DATA_ROOT and
write under GRID_OUT_ROOT (unset: /Volumes/seagate). This script sets both from
--data-root and --out-root, then checks, one line each, PASS or FAIL with the
reason, and carries on after a failure:

  1. Python, and every package the three scripts (and the source code they
     execute) import: version and the folder it was imported from.
  2. CUDA and the GPU name.
  3. The three scripts and their helper scripts are present, and each script
     resolves its data and output folders under the given roots.
  4. Every data file the scripts read exists under --data-root with the array
     shape measured on the Mac on 2026-12-03 (headers only; no array is read
     whole except lsst.npz, 8.6 MB).
  5. Every source file the per-time-step script executes (DeepLOB notebook,
     TLOB repo, TransLOB, Qlib model files, MASTER, the option panel's IPCA).
  6. A test file is written and deleted in --out-root and in TMPDIR.
  7. esig: whether it imports, which Signatures backend the scripts pick, and
     where esig imports, aeon's SignatureTransformer against the numpy port.
  8. Each script's --smoke on one small dataset, stopped after --smoke-seconds:
     per-series on LSST (300 series), per-time-step on FI-2010 (published
     split, <= 1,500 training samples), transformations on LSST (150 series). The transformation
     smoke leaves out tsfresh_selected, which needs --tsfresh-selected-features.
     On macOS a smoke is stopped if swap use passes 4 GB.

Usage:
    python f41_server_check.py --data-root DIR --out-root DIR --smoke-seconds S --smoke-combine {cross,one_at_a_time}
    add --no-smoke to skip step 8.
"""
import os
# The server's GPU nodes (NVIDIA driver 580, CUDA 13) crash when stumpy, imported by tsfresh, compiles a
# numba CUDA kernel at import. No f41 model uses numba on the GPU; torch keeps its own CUDA.
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')
import sys
import json
import time
import signal
import argparse
import platform
import importlib
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BENCH = ROOT / 'tests/experiments/benchmarks'      # the helper scripts stay there
SCRIPTS = ['f41_per_series_model_scores.py', 'f41_per_time_step_model_scores.py',
           'f41_transform_to_vector_scores.py']
HELPERS = ['grid_s_seconds_per_fit.py', 'b11_speck_published.py']
MAC_SWAP_STOP_GB = 4.0

RESULTS = []


def report(ok, what, why=''):
    RESULTS.append((ok, what))
    print(f"{'PASS' if ok else 'FAIL'}  {what}{('  -- ' + why) if why else ''}", flush=True)


def info(text):
    print(f'      {text}', flush=True)


def retry(fn, *a, tries=5, wait=3.0, **k):
    for i in range(tries):
        try:
            return fn(*a, **k)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)


# ═══════════════════════════ 1. Python and packages ═══════════════════════════
# (import name, why the grid scripts need it)
PACKAGES = [
    ('numpy', 'all three scripts'),
    ('scipy', 'per-time-step: pearsonr, spearmanr, norm; kirby'),
    ('pandas', 'all three scripts, MASTER base_model.py, Qlib DoubleEnsemble'),
    ('sklearn', 'forests, folds, metrics; kirby'),
    ('torch', 'every network'),
    ('aeon', 'interval forests, QUANT, Catch22, TSFresh, Signatures'),
    ('tsfresh', 'aeon TSFresh / TSFreshRelevant; tsfresh FeatureSelector'),
    ('statsmodels', 'tsfresh'),
    ('numba', 'aeon'),
    ('pycatch22', 'catch22 (aeon Catch22)'),
    ('esig', 'aeon SignatureTransformer; without it the scripts use the numpy port'),
    ('lightgbm', 'tree models, Qlib DoubleEnsemble, fast-tier lightgbm'),
    ('xgboost', 'per-time-step tree models'),
    ('psutil', 'memory limits in all three scripts'),
    ('einops', 'TLOB source (models/tlob.py)'),
    ('matplotlib', 'TLOB source (models/tlob.py imports matplotlib.pyplot)'),
    ('seaborn', 'TLOB source (models/tlob.py)'),
    ('kirby', 'fast-tier models, DNN, FeatureScaler (src/kirby)'),
]


def check_python_and_packages():
    print('\n== 1. Python and packages')
    info(f'python {sys.version.split()[0]} at {sys.executable}')
    info(f'PYTHONPATH={os.environ.get("PYTHONPATH", "")}')
    for name, why in PACKAGES:
        try:
            m = importlib.import_module(name)
            ver = getattr(m, '__version__', None) or getattr(m, 'VERSION', None) or 'no __version__'
            where = getattr(m, '__file__', None) or str(getattr(m, '__path__', ''))
            report(True, f'import {name} {ver}', f'from {where}')
        except Exception as e:                          # ImportError, or a broken binary
            report(False, f'import {name}', f'{type(e).__name__}: {str(e)[:200]} (needed by: {why})')
    if 'matplotlib' in sys.modules:
        info(f'matplotlib backend {sys.modules["matplotlib"].get_backend()}')


# ═══════════════════════════ 2. CUDA ═══════════════════════════

def check_cuda():
    print('\n== 2. CUDA and GPU')
    try:
        import torch
    except Exception as e:
        report(False, 'CUDA', f'torch does not import: {e}')
        return
    info(f'torch {torch.__version__}, built for CUDA {torch.version.cuda}')
    if torch.cuda.is_available():
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        try:
            x = torch.ones(1000, 1000, device='cuda')
            s = float((x @ x).sum())
            report(s == 1e9, f'CUDA available, {len(names)} GPU(s): {", ".join(names)}',
                   f'one 1000 x 1000 matrix product on the GPU summed to {s:.0f} (expected 1000000000)')
        except Exception as e:
            report(False, f'CUDA available ({", ".join(names)})', f'a matrix product on the GPU failed: {e}')
    else:
        report(False, 'CUDA', f'torch.cuda.is_available() is False on {platform.node()} '
                              '(networks would run on the CPU)')


# ═══════════════════════════ 3. scripts and roots ═══════════════════════════

def check_scripts(data_root, out_root):
    print('\n== 3. Scripts and the folders they resolve')
    for s in SCRIPTS + HELPERS:
        p = (HERE if s in SCRIPTS else BENCH) / s
        report(p.exists(), f'script {s} present', str(p) if p.exists() else f'{p} missing (untracked in git '
               'until committed; it reaches the server only through a commit and pull, or a copy)')
    sys.path.insert(0, str(HERE))
    expect = {
        'f41_per_series_model_scores': dict(OUT=out_root / 'grid_per_series_scores',
                                             DATA_ROOT=data_root),
        'f41_per_time_step_model_scores': dict(OUT=out_root / 'grid_per_time_step_scores',
                                                DATA=data_root / 'grid_t_data',
                                                FI_SRC=data_root / 'finance_intake_sources/fi2010'),
        'f41_transform_to_vector_scores': dict(OUT=out_root / 'grid_transform_scores',
                                                DATA=data_root / 'grid_t_data'),
    }
    for mod, attrs in expect.items():
        try:
            m = importlib.import_module(mod)
        except Exception as e:
            report(False, f'{mod} imports', f'{type(e).__name__}: {str(e)[:200]}')
            continue
        for a, want in attrs.items():
            got = getattr(m, a, None)
            report(got is not None and Path(got) == want, f'{mod}.{a} = {got}',
                   '' if got is not None and Path(got) == want else f'expected {want}')


# ═══════════════════════════ 4. data ═══════════════════════════
# (path under --data-root, expected shape measured on the Mac 2026-12-03, used by)
NPY = [
    ('benchmarks_protocol/robo6/arrays/mag.npy', (7080, 10000), 'per-series robo6'),
    ('benchmarks_protocol/robo6/arrays/phase.npy', (7080, 10000), 'per-series robo6'),
    ('grid_t_data/fi2010/X.npy', (5, 147155, 144), 'per-time-step fi2010'),
    ('grid_t_data/fi2010/y.npy', (5, 147155, 5), 'per-time-step fi2010'),
    ('grid_t_data/fi2010/time.npy', (147155,), 'per-time-step fi2010'),
    ('grid_t_data/lobench/X.npy', (50, 47410, 40), 'per-time-step lobench'),
    ('grid_t_data/lobench/y.npy', (50, 47410), 'per-time-step lobench'),
    ('grid_t_data/lobench/time.npy', (47410,), 'per-time-step lobench'),
    ('grid_t_data/lobench/session.npy', (47410,), 'per-time-step lobench'),
    ('grid_t_data/qlib_csi300_alpha158/X.npy', (682, 3011, 158), 'per-time-step qlib_csi300_alpha158'),
    ('grid_t_data/qlib_csi300_alpha158/y.npy', (682, 3011), 'per-time-step qlib_csi300_alpha158'),
    ('grid_t_data/qlib_csi300_alpha158/time.npy', (3011,), 'per-time-step qlib_csi300_alpha158'),
    ('grid_t_data/master/last_day/X.npy', (808, 3649, 221), 'per-time-step master_last_day'),
    ('grid_t_data/master/last_day/y.npy', (808, 3649), 'per-time-step master_last_day'),
    ('grid_t_data/master/last_day/y_h2.npy', (808, 3649), 'per-time-step master_last_day label horizon 2'),
    ('grid_t_data/master/last_day/y_h7.npy', (808, 3649), 'per-time-step master_last_day label horizon 7'),
    ('grid_t_data/master/last_day/y_h10.npy', (808, 3649), 'per-time-step master_last_day label horizon 10'),
    ('grid_t_data/master/last_day/time.npy', (3649,), 'per-time-step master_last_day'),
    ('grid_t_data/master/last_day/split.npy', (808, 3649), 'per-time-step master_last_day'),
    ('grid_t_data/master/last_day/entities.npy', (808,), 'per-time-step master_last_day'),
    ('grid_t_data/master/window_8d/X.npy', (808, 3649, 1768), 'per-time-step master_window_8d'),
    ('grid_t_data/master/window_8d/y.npy', (808, 3649), 'per-time-step master_window_8d'),
    ('grid_t_data/master/window_8d/y_h2.npy', (808, 3649), 'per-time-step master_window_8d label horizon 2'),
    ('grid_t_data/master/window_8d/y_h7.npy', (808, 3649), 'per-time-step master_window_8d label horizon 7'),
    ('grid_t_data/master/window_8d/y_h10.npy', (808, 3649), 'per-time-step master_window_8d label horizon 10'),
    ('grid_t_data/master/window_8d/time.npy', (3649,), 'per-time-step master_window_8d'),
    ('grid_t_data/master/window_8d/split.npy', (808, 3649), 'per-time-step master_window_8d'),
    ('grid_t_data/master/window_8d/entities.npy', (808,), 'per-time-step master_window_8d'),
    ('grid_t_data/corporate_bonds/X.npy', (1207, 218, 81), 'per-time-step corporate_bonds'),
    ('grid_t_data/corporate_bonds/y.npy', (1207, 218), 'per-time-step corporate_bonds'),
    ('grid_t_data/corporate_bonds/time.npy', (218,), 'per-time-step corporate_bonds'),
    ('grid_t_data/option_panel/X.npy', (7862, 323, 46), 'per-time-step option_panel'),
    ('grid_t_data/option_panel/y.npy', (7862, 323, 10), 'per-time-step option_panel'),
    ('grid_t_data/option_panel/time.npy', (323,), 'per-time-step option_panel'),
    ('grid_t_data/option_panel/time_end.npy', (323,), 'transformations option_panel label rule'),
]
OTHER_FILES = [
    ('grid_t_data/fi2010/load.py', 'fi2010'), ('grid_t_data/fi2010/meta.json', 'fi2010'),
    ('grid_t_data/lobench/load.py', 'lobench'), ('grid_t_data/lobench/meta.json', 'lobench'),
    ('grid_t_data/qlib_csi300_alpha158/load.py', 'qlib_csi300_alpha158'),
    ('grid_t_data/qlib_csi300_alpha158/meta.json', 'qlib_csi300_alpha158'),
    ('grid_t_data/master/load.py', 'master'), ('grid_t_data/master/last_day/meta.json', 'master_last_day'),
    ('grid_t_data/master/window_8d/meta.json', 'master_window_8d'),
    ('grid_t_data/corporate_bonds/load.py', 'corporate_bonds'),
    ('grid_t_data/corporate_bonds/meta.json', 'corporate_bonds'),
    ('grid_t_data/option_panel/load.py', 'option_panel'), ('grid_t_data/option_panel/meta.json', 'option_panel'),
    ('grid_s_timing/seconds_both_20261202_191602.jsonl', 'per-series --dry-run hours only'),
]


def check_data(data_root):
    import numpy as np
    print(f'\n== 4. Data under {data_root}')
    report(data_root.is_dir(), f'data root {data_root} is a folder')
    for rel, shape, used in NPY:
        p = data_root / rel
        try:
            a = retry(np.load, p, mmap_mode='r', allow_pickle=False)
            got = tuple(a.shape)
            report(got == shape, f'{rel} shape {got}', f'expected {shape} ({used})' if got != shape else used)
        except Exception as e:
            report(False, f'{rel}', f'{type(e).__name__}: {str(e)[:160]} ({used})')
    # LSST: one npz, read whole (8.6 MB)
    p = data_root / 'benchmarks_protocol/lsst/lsst.npz'
    try:
        d = retry(np.load, p, allow_pickle=True)
        got = {k: tuple(d[k].shape) for k in ('X', 'y')}
        want = {'X': (4925, 6, 36), 'y': (4925,)}
        report(got == want, f'benchmarks_protocol/lsst/lsst.npz X {got["X"]}, y {got["y"]}',
               f'expected {want}' if got != want else 'per-series lsst')
    except Exception as e:
        report(False, 'benchmarks_protocol/lsst/lsst.npz', f'{type(e).__name__}: {str(e)[:160]}')
    # Crop: two text files, counted line by line (rows; 1 label + 46 time steps per row)
    for f, rows in (('Crop_TRAIN.txt', 7200), ('Crop_TEST.txt', 16800)):
        p = data_root / 'benchmarks_protocol/ucr_crop/raw/Crop' / f
        try:
            with open(p) as fh:
                first = fh.readline()
                n = 1 + sum(1 for _ in fh)
            c = len(first.split())
            report((n, c) == (rows, 47), f'{p.relative_to(data_root)} {n} rows x {c} numbers',
                   f'expected {rows} rows x 47 numbers' if (n, c) != (rows, 47) else 'per-series crop')
        except Exception as e:
            report(False, f'{p.relative_to(data_root)}', f'{type(e).__name__}: {str(e)[:160]}')
    p = data_root / 'benchmarks_protocol/robo6/arrays/meta.csv'
    try:
        with open(p) as fh:
            n = sum(1 for _ in fh) - 1
        report(n == 7080, f'benchmarks_protocol/robo6/arrays/meta.csv {n} rows', 'expected 7080' if n != 7080 else '')
    except Exception as e:
        report(False, 'benchmarks_protocol/robo6/arrays/meta.csv', f'{type(e).__name__}: {str(e)[:160]}')
    for rel, used in OTHER_FILES:
        p = data_root / rel
        report(p.is_file(), f'{rel} present', used if p.is_file() else f'missing ({used})')


# ═══════════════════════════ 5. source code the per-time-step script executes ═══════════════════════════

def check_sources(data_root):
    print('\n== 5. Source files the per-time-step script executes')
    fi = data_root / 'finance_intake_sources/fi2010'
    q = data_root / 'grid_t_data/_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model'
    files = [
        (fi / 'code_deeplob_ff14d7c/jupyter_pytorch/run_train_pytorch.ipynb', 'DeepLOB'),
        (fi / 'code_tlob_f1c0af4/models/tlob.py', 'TLOB'),
        (fi / 'code_tlob_f1c0af4/models/mlplob.py', 'MLPLOB'),
        (fi / 'code_tlob_f1c0af4/models/binctabl.py', 'BiN-CTABL'),
        (fi / 'code_tlob_f1c0af4/models/bin.py', 'BiN layer of TLOB, MLPLOB, BiN-CTABL'),
        (fi / 'code_lobcast_v0_c2a81d1/src/models/translob/translob.py', 'TransLOB'),
        (q / 'tcn.py', 'Qlib TCN'), (q / 'pytorch_lstm_ts.py', 'Qlib LSTM'), (q / 'pytorch_gru_ts.py', 'Qlib GRU'),
        (q / 'pytorch_tcn_ts.py', 'Qlib TCN'), (q / 'pytorch_transformer_ts.py', 'Qlib Transformer'),
        (q / 'double_ensemble.py', 'Qlib DoubleEnsemble'),
        (data_root / 'grid_t_data/option_panel/checks/check_option_panel.py', 'IPCA'),
        (ROOT / 'scratchpad/new_dataset_intake/grid_model_options_2026-12-02/T_web/master/master.py', 'MASTER'),
        (ROOT / 'scratchpad/new_dataset_intake/grid_model_options_2026-12-02/T_web/master/base_model.py', 'MASTER'),
    ]
    for p, used in files:
        report(p.is_file(), f'{used}: {p}', '' if p.is_file() else 'missing')
    # the TLOB modules import einops, matplotlib, seaborn at module level: import them as the script does
    try:
        sys.path.insert(0, str(HERE))
        ts = importlib.import_module('f41_per_time_step_model_scores')
        ts._tlob_modules('cpu')
        report(True, 'TLOB, MLPLOB, BiN-CTABL modules import from the TLOB repo')
    except Exception as e:
        report(False, 'TLOB, MLPLOB, BiN-CTABL modules import from the TLOB repo', f'{type(e).__name__}: {str(e)[:200]}')
    try:
        Q = ts._qlib_classes()
        report(True, f'Qlib model classes built from source without importing qlib: {", ".join(Q)}')
    except Exception as e:
        report(False, 'Qlib model classes built from source', f'{type(e).__name__}: {str(e)[:200]}')


# ═══════════════════════════ 6. writing ═══════════════════════════

def check_write(out_root):
    print('\n== 6. Writing')
    for label, d in (('out root', out_root), ('TMPDIR', Path(os.environ.get('TMPDIR') or '/tmp'))):
        p = d / f'grid_server_check_{os.getpid()}.tmp'
        try:
            d.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b'x' * 1_000_000)
            n = p.stat().st_size
            p.unlink()
            report(n == 1_000_000 and not p.exists(), f'{label} {d}: 1,000,000-byte file written and deleted')
        except Exception as e:
            report(False, f'{label} {d}: write and delete', f'{type(e).__name__}: {str(e)[:200]}')


# ═══════════════════════════ 7. esig and Signatures ═══════════════════════════

def check_signatures():
    import numpy as np
    print('\n== 7. esig and the Signatures path')
    try:
        import esig
        esig_ok, why = True, f'esig {getattr(esig, "__version__", "?")} from {esig.__file__}'
    except Exception as e:
        esig_ok, why = False, f'{type(e).__name__}: {str(e)[:200]}'
    report(esig_ok, 'esig imports', why)
    try:
        ps = importlib.import_module('f41_per_series_model_scores')
        _, _, backend = ps.make_transform('signatures', {}, None)
        backend = backend if isinstance(backend, str) else 'aeon SignatureTransformer'
        report(True, f'per-series script Signatures backend: {backend}')
    except Exception as e:
        report(False, 'per-series script Signatures backend', f'{type(e).__name__}: {str(e)[:200]}')
        return
    if not esig_ok:
        report(False, 'aeon SignatureTransformer against the numpy port', 'not run: esig does not import, so the '
               'scripts use the numpy port')
        return
    try:
        from aeon.transformations.collection.signature_based import SignatureTransformer
        X = np.random.default_rng(42).normal(size=(4, 3, 20))
        A = np.asarray(SignatureTransformer().fit_transform(X), dtype=np.float64)
        B = ps.signatures_numpy(X)
        if A.shape != B.shape:
            report(False, 'aeon SignatureTransformer against the numpy port', f'shapes {A.shape} vs {B.shape}')
            return
        d = float(np.abs(A - B).max())
        report(np.allclose(A, B, rtol=1e-6, atol=1e-9), 'aeon SignatureTransformer against the numpy port, '
               f'4 random series x 3 channels x 20 steps: {A.shape[1]} features each',
               f'largest absolute difference {d:.3g}, largest absolute value {float(np.abs(A).max()):.3g}')
    except Exception as e:
        report(False, 'aeon SignatureTransformer against the numpy port', f'{type(e).__name__}: {str(e)[:200]}')


# ═══════════════════════════ 8. smokes ═══════════════════════════

def swap_gb():
    if sys.platform != 'darwin':
        return None
    try:
        s = subprocess.run(['sysctl', 'vm.swapusage'], capture_output=True, text=True).stdout
        used = s.split('used =')[1].split()[0]
        return float(used.rstrip('M')) / 1024
    except Exception:
        return None


def run_smoke(label, cmd, seconds, log_dir, out_marker):
    print(f'\n-- smoke: {label}', flush=True)
    info('command: ' + ' '.join(cmd))
    sw = swap_gb()
    if sw is not None and sw > MAC_SWAP_STOP_GB:
        report(False, f'smoke {label}', f'not started: swap use {sw:.2f} GB is above {MAC_SWAP_STOP_GB} GB')
        return
    log = log_dir / f'grid_server_check_{label}_{time.strftime("%Y%m%d_%H%M%S")}.log'
    t0 = time.time()
    with open(log, 'w') as fh:
        p = subprocess.Popen(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        stop = None
        while p.poll() is None:
            time.sleep(5)
            if time.time() - t0 > seconds:
                stop = f'stopped at the {seconds:.0f} s time box'
            sw = swap_gb()
            if sw is not None and sw > MAC_SWAP_STOP_GB:
                stop = f'stopped: swap use {sw:.2f} GB passed {MAC_SWAP_STOP_GB} GB'
            if stop:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                break
    secs = time.time() - t0
    text = log.read_text(errors='replace')
    out = None
    for line in text.splitlines():
        if out_marker in line:
            out = line.split(out_marker, 1)[1].strip().split(';')[0].strip()
            break
    counts, errors = {}, []
    if out and Path(out).exists():
        for line in Path(out).read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            st = d.get('status', '?')
            counts[st] = counts.get(st, 0) + 1
            if st == 'error':
                errors.append(f"{d.get('dataset')} | {d.get('model', d.get('transformation'))} | "
                              f"{str(d.get('error', ''))[:160]}")
    info(f'log {log}')
    info(f'output {out}')
    info(f'{secs:.0f} s; exit code {p.returncode}; ' + (stop or 'finished') + '; lines by status: '
         + (', '.join(f'{k} {v}' for k, v in sorted(counts.items())) or 'none'))
    for e in errors[:10]:
        info('error: ' + e)
    if p.returncode not in (0, None) and not stop:
        tail = '\n'.join(text.splitlines()[-15:])
        info('last lines of the log:\n' + tail)
    ok = counts.get('ok', 0) > 0 and not errors and (p.returncode == 0 or stop is not None and 'swap' not in stop)
    why = (f"{counts.get('ok', 0)} fits ok, {len(errors)} errors" + (f', {stop}' if stop else ''))
    report(ok, f'smoke {label}', why)


def check_smokes(args, out_root):
    print('\n== 8. Smokes (time box %.0f s each)' % args.smoke_seconds)
    log_dir = out_root / 'grid_server_check_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    mac = ['--max-rss-gb', '6', '--max-swap-gb', '4'] if sys.platform == 'darwin' else []
    run_smoke('per_series_lsst', [py, 'f41_per_series_model_scores.py', '--smoke', '--combine', args.smoke_combine],
              args.smoke_seconds, log_dir, 'writing ')
    run_smoke('per_time_step_fi2010', [py, 'f41_per_time_step_model_scores.py', '--smoke', '--combine',
                                       args.smoke_combine], args.smoke_seconds, log_dir, 'writing ')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    run_smoke('transformations_lsst', [py, 'f41_transform_to_vector_scores.py', '--smoke', '--datasets', 'lsst',
                                       '--transformations', 'quant', 'tsfresh_all', 'tsf_set', 'catch22', 'signatures',
                                       '--out-name', f'grid_server_check_smoke_{stamp}.jsonl'] + mac,
              args.smoke_seconds, log_dir, '-> ')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data-root', required=True, help='folder holding benchmarks_protocol/, grid_t_data/, '
                    'finance_intake_sources/, grid_s_timing/ (on the Mac: /Volumes/seagate)')
    ap.add_argument('--out-root', required=True, help='folder the scripts write their score folders into')
    ap.add_argument('--smoke-seconds', type=float, help='time box for each smoke (required unless --no-smoke)')
    ap.add_argument('--smoke-combine', choices=['cross', 'one_at_a_time'],
                    help='--combine passed to the per-series and per-time-step smokes (required unless --no-smoke)')
    ap.add_argument('--no-smoke', action='store_true')
    args = ap.parse_args()
    if not args.no_smoke and (args.smoke_seconds is None or args.smoke_combine is None):
        ap.error('--smoke-seconds and --smoke-combine are required unless --no-smoke; they have no default')
    data_root, out_root = Path(args.data_root).resolve(), Path(args.out_root).resolve()
    os.environ['GRID_DATA_ROOT'] = str(data_root)
    os.environ['GRID_OUT_ROOT'] = str(out_root)
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    print(f'f41_server_check on {platform.node()} ({platform.platform()}), {time.strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'GRID_DATA_ROOT={data_root}  GRID_OUT_ROOT={out_root}  TMPDIR={os.environ.get("TMPDIR", "")}')
    steps = [check_python_and_packages, check_cuda, lambda: check_scripts(data_root, out_root),
             lambda: check_data(data_root), lambda: check_sources(data_root), lambda: check_write(out_root),
             check_signatures]
    if not args.no_smoke:
        steps.append(lambda: check_smokes(args, out_root))
    for step in steps:
        try:
            step()
        except Exception as e:                          # one broken step never stops the others
            report(False, f'step {getattr(step, "__name__", "")} raised', f'{type(e).__name__}: {str(e)[:300]}')
    n_fail = sum(1 for ok, _ in RESULTS if not ok)
    print(f'\n{len(RESULTS)} checks: {len(RESULTS) - n_fail} PASS, {n_fail} FAIL')
    for ok, what in RESULTS:
        if not ok:
            print(f'  FAIL  {what}')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
