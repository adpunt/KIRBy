#!/bin/bash
# Environment setup for KIRBy
# Called by SLURM scripts before running experiments

# Force unbuffered Python output so SLURM logs show progress in real time
export PYTHONUNBUFFERED=1

# Native-library thread count — SPLIT to avoid nested oversubscription.
# The dominant cost is xgboost + lightgbm, which parallelise via OpenMP, so OMP
# gets the whole CPU allocation (capping it to 1 was a large regression for the
# exact models that dominate runtime). But sklearn models (RF/KNN) parallelise
# via joblib n_jobs=-1, and if BLAS/numba ALSO each spawn N threads underneath,
# you get N×N threads on N cores — the contention slowdown + the known
# numba+BLAS+joblib nesting crash. So BLAS/numba/veclib are pinned to 1: the
# heavy OpenMP models keep the full node, the nested libraries don't multiply.
# (Determinism of BLAS-computed reps is a free side benefit, not the goal — the
#  rep cache is name-keyed so it never drifts regardless.)
_KIRBY_THREADS="${SLURM_CPUS_PER_TASK:-$(nproc 2>/dev/null || echo 1)}"
export OMP_NUM_THREADS="$_KIRBY_THREADS"   # xgboost/lightgbm OpenMP — keep full
export OPENBLAS_NUM_THREADS=1              # prevent BLAS nesting under joblib
export MKL_NUM_THREADS=1                   # prevent MKL nesting under joblib
export NUMBA_NUM_THREADS=1                 # numba was named in the crash trigger
export VECLIB_MAXIMUM_THREADS=1            # macOS Accelerate, harmless on ARC
# tsfresh compiles its feature calculators with numba, and numba looks for a
# CUDA driver as it imports. Exported here because it has to be set BEFORE the
# first import of tsfresh, and every run that touches per-series or
# per-time-step input sources this file first. The f41 job files set the same
# variable themselves (f41_score_job.sh:26), as they never source this file.
export NUMBA_DISABLE_CUDA=1

# Redirect all caches and user packages to /data/ (home quota is tiny on ARC)
# Load secrets (.env is gitignored)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || pwd)"
if [ -f "$SCRIPT_DIR/.env" ]; then
    export $(grep -v '^#' "$SCRIPT_DIR/.env" | xargs)
fi

# ---------------------------------------------------------------
# Activate venv if available. The py311-kirby venv has Python 3.11
# which is required for ESM-C, ESM3, SaProt, Boltz-2 (Phase 4B).
# If the venv doesn't exist, fall back to system Python.
# ---------------------------------------------------------------
VENV_DIR="/data/stat-cadd/scat9264/py311-kirby"
if [ -d "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
    source "$VENV_DIR/bin/activate"
    echo "Activated venv: $VENV_DIR ($(python --version 2>&1))"
else
    echo "No venv found at $VENV_DIR — using system Python ($(python --version 2>&1))"
    echo "  Phase 4B models (ESM3, SaProt, Boltz-2) require Python >=3.10."
    echo "  Create venv: python3.11 -m venv $VENV_DIR"
fi

# 2026-05-07: stat-cadd group quota at 99.9%, repo migrated to stat-ecr.
# READ-ONLY caches (HF, torch, pip, models) stay on stat-cadd — no writes
# needed at job-time, just read from existing locations.
# WRITES go to stat-ecr: KIRBY_CACHE_DIR (search/baseline/folds caches),
# slurm logs (CWD-at-submit), tests/results/* (inside repo).
export HF_HOME=/data/stat-cadd/scat9264/.cache/huggingface
export TORCH_HOME=/data/stat-cadd/scat9264/.cache/torch
export PIP_CACHE_DIR=/data/stat-cadd/scat9264/.cache/pip
export KIRBY_CACHE_DIR=/data/stat-ecr/scat9264/.cache/kirby
export KIRBY_MODELS_DIR=/data/stat-cadd/scat9264/kirby_models
# PYTHONUSERBASE only matters outside venv — inside venv, pip installs to venv
if [ -z "${VIRTUAL_ENV:-}" ]; then
    export PYTHONUSERBASE=/data/stat-cadd/scat9264/.local
fi

# Suppress RDKit C++ deprecation warnings (GetValence etc.) and threadpoolctl
# ctypes crashes. Both are harmless stderr noise from C extensions that can't be
# caught by Python's warnings module or RDLogger.DisableLog.
export KIRBY_STDERR_FILTER="grep -v -e 'DEPRECATION WARNING' -e 'threadpoolctl' -e 'ctypes callback' -e 'AttributeError.*split'"

# ---------------------------------------------------------------
# Non-pip binaries for the BCR-seq assembly pipelines (T-Ab.2):
# sra-tools, igblast, vsearch, seqkit, entrez-direct. Installed
# one-time via `scripts/install_bcr_binaries.sh` (matches the
# MolE / MINT precedent below — not run per-job). When $REPO/bin
# is absent the rest of the pipeline is unaffected.
# ---------------------------------------------------------------
if [ -d "$SCRIPT_DIR/bin" ]; then
    export PATH="$SCRIPT_DIR/bin:$PATH"
    if [ -f "$SCRIPT_DIR/bin/.igdata" ]; then
        IGDATA_PATH="$(cat "$SCRIPT_DIR/bin/.igdata")"
        [ -d "$IGDATA_PATH" ] && export IGDATA="$IGDATA_PATH"
    fi
fi

# Ensure user packages override system Anaconda packages (only outside venv)
if [ -z "${VIRTUAL_ENV:-}" ]; then
    USER_SITE=$(python -c "import site; print(site.getusersitepackages())" 2>/dev/null)
    if [ -n "$USER_SITE" ] && [ -d "$USER_SITE" ]; then
        export PYTHONPATH="$USER_SITE${PYTHONPATH:+:$PYTHONPATH}"
    fi

    # Fix threadpoolctl crash from system Anaconda's old version (2022.05).
    pip install --user "threadpoolctl>=3.1" -q 2>/dev/null
else
    # Inside venv: clear any stale PYTHONPATH that points to user site-packages
    # (e.g. from a previous setup.sh run without the venv). This prevents
    # Python 3.9 packages from ~/.local leaking into the 3.11 venv.
    unset PYTHONPATH
    export PYTHONNOUSERSITE=1
fi

# Fast mode: skip all install checks (for precompute and other batch jobs
# ── Jobs queued under the old names serve the two current ledgers ─────────────
# Every job submitted before the ledgers existed (x_<category>_<dataset>,
# opig_<name>, pc_<dataset>_x<N>) sources this file at run time from a frozen
# copy of its script. It keeps its queue position and allocation, and runs
# ledgers_worker.sh (the Papers 2 and 3 ledger and the screening ledger). `exec`
# replaces the sourcing script, so the frozen body never runs and the old
# experiments' ledger (CURRENT_RUN) is never written. Since 2026-11-05; before
# that these jobs ran tests/experiments/worker.py on CURRENT_RUN. Off when
# KIRBY_LEDGER_MANAGED is set (the workers' own subprocesses) or when
# KIRBY_NO_REDIRECT=1. An srun shell has SLURM_JOB_NAME=bash, so it is never
# redirected.
_kirby_ledger_redirect() {
case "${SLURM_JOB_NAME:-}" in
    x_*|opig_*|pc_*)
        if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${KIRBY_LEDGER_MANAGED:-}" ] \
           && [ "${KIRBY_NO_REDIRECT:-0}" != "1" ]; then
            echo "[setup.sh] job ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) has an old name: running ledgers_worker.sh instead of its own body"
            exec bash "${SCRIPT_DIR}/tests/slurm_scripts/ledgers_worker.sh"
        fi ;;
esac
}

# where the venv is already set up). Set KIRBY_SKIP_INSTALLS=1 before sourcing.
if [ "${KIRBY_SKIP_INSTALLS:-0}" = "1" ]; then
    echo "[setup.sh] skip mode: loading CUDA module..."
    module load CUDA 2>/dev/null || true
    echo "[setup.sh] CUDA module done"
    # Set torch lib path without importing torch (avoids contention on shared nodes)
    _TORCH_DIR="${VENV_DIR}/lib/python3.11/site-packages/torch/lib"
    if [ -d "$_TORCH_DIR" ]; then
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$_TORCH_DIR"
    fi
    # hmmscan for ANARCI. Every worker job runs in skip mode (worker.sh), which
    # used to return before the HMMER block below, so hmmscan was on PATH only on
    # nodes that ship one. ANARCI then raised on every sequence elsewhere: s01
    # skipped its CDR counts on ddg_combined (htc-c031), ginkgo_colloidal
    # (htc-c015) and flab_thermo_tresanco (htc-g011) but ran on ginkgo_hic
    # (htc-c065), and opig_graphinity could not build antiberty_cdr/prot_t5_cdr.
    # Same lookup as the full path below, without building anything.
    if ! command -v hmmscan >/dev/null 2>&1; then
        module load HMMER 2>/dev/null || true
    fi
    if ! command -v hmmscan >/dev/null 2>&1; then
        for _p in "${VIRTUAL_ENV:-}" "$HOME/.local"; do
            if [ -n "$_p" ] && [ -x "$_p/bin/hmmscan" ]; then
                export PATH="$_p/bin:$PATH"; break
            fi
        done
    fi
    command -v hmmscan >/dev/null 2>&1 \
        || echo "[setup.sh] WARNING (skip mode): no hmmscan on PATH — ANARCI numbering fails, so CDR features and CDR counts are unavailable. Source setup.sh once without KIRBY_SKIP_INSTALLS to build HMMER."
    # aeon, tsai, tsfresh and captum 0.8.0 are not installed in skip mode, and
    # every worker job runs in skip mode (worker.sh:20). Named in the job's
    # first lines, so a per-series or per-time-step run says what it lacks
    # before it reads a dataset. Nothing is imported here: find_spec and the
    # installed-version record cost milliseconds, where `import tsai` costs 8
    # seconds.
    _KIRBY_GRID_MISSING=$(python -c "
import importlib.util as u
from importlib.metadata import version, PackageNotFoundError
missing = [m for m in ('aeon', 'tsai', 'tsfresh') if u.find_spec(m) is None]
try:
    v = version('captum')
    if tuple(int(p) for p in v.split('.')[:2]) < (0, 8):
        missing.append('captum 0.8.0 or newer (this venv has ' + v + ')')
except PackageNotFoundError:
    missing.append('captum 0.8.0 or newer')
print(', '.join(missing))
" 2>/dev/null)
    if [ -n "${_KIRBY_GRID_MISSING:-}" ]; then
        echo "[setup.sh] WARNING (skip mode): $_KIRBY_GRID_MISSING missing — per-series and per-time-step input raises ModuleNotFoundError. Source setup.sh once without KIRBY_SKIP_INSTALLS to install them."
    fi
    echo "[setup.sh] setup complete (skip mode)"
    _kirby_ledger_redirect
    return 0 2>/dev/null || exit 0
fi

# constraints.txt locks numpy/pandas/scipy/sklearn/torch so NO pip install can upgrade them
CONSTRAINTS="-c ${SCRIPT_DIR}/constraints.txt"

# Core scientific stack — only install if broken
if ! python -c "import numpy, pandas, scipy, sklearn" 2>/dev/null; then
    echo "Fixing broken scientific stack..."
    pip install numpy==1.26.4 pandas==2.2.0 scipy==1.11.4 scikit-learn==1.6.1 pytz==2023.3.post1 \
        || { echo "FATAL: core scientific stack install failed"; return 1 2>/dev/null || exit 1; }
fi

PY_MINOR=$(python -c "import sys; print(sys.version_info.minor)" 2>/dev/null)

# Load CUDA module (ARC cluster) — must come first so real CUPTI libs take
# priority over PyTorch's stub libcupti.so
module load CUDA 2>/dev/null || true
TORCH_LIB=$(python -c "import torch; print(torch.__path__[0] + '/lib')" 2>/dev/null)
if [ -n "$TORCH_LIB" ] && [ -d "$TORCH_LIB" ]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$TORCH_LIB"
fi

# Install kirby package (editable) — core deps only.
# Domain extras (torch, transformers, scanpy, etc.) are assumed to already be
# in the venv from initial setup. We do NOT re-resolve extras on every job
# because that risks breaking a working environment.
pip install --quiet --no-deps -e . 2>/dev/null || true

# Only install packages if not already present — avoids breaking torch-cluster/PyG
_install_if_missing() {
    python -c "import $1" 2>/dev/null || pip install --quiet $CONSTRAINTS "$2" 2>/dev/null || true
}

# --- Core ML models (Phase 2) ---
_install_if_missing lightgbm lightgbm
if [ "${PY_MINOR:-9}" -ge 10 ]; then
    _install_if_missing xgboost xgboost
else
    _install_if_missing xgboost 'xgboost<3'
fi
_install_if_missing catboost catboost
# quantile_forest: the quantile regression forest (QuantileForestEstimator,
# n07 quantile_clip, f36). gpytorch: hetero_gp (HeteroscedasticGPEstimator).
# Both were missing on htc on 2026-10-04 and every call failed with
# ModuleNotFoundError. Versions from requirements-working.txt.
_install_if_missing quantile_forest 'quantile-forest==1.4.1'
_install_if_missing gpytorch 'gpytorch==1.14.3'

# --- Feature importance / interpretability ---
_install_if_missing shap 'shap<0.50'
# captum 0.8.0 or newer, not merely "a captum". 0.8.0 deletes every layer's LRP
# rule after each LRP.attribute call, so the per-series LRP importance methods
# set the rules again before every batch, and every importance measurement of
# that work was made on 0.8.0. captum 0.7.0 has never been run with that code,
# so an installed 0.7.0 is upgraded here instead of being kept by a bare
# `import captum` check.
if ! python -c "import captum
raise SystemExit(0 if tuple(int(p) for p in captum.__version__.split('.')[:2]) >= (0, 8) else 1)" 2>/dev/null; then
    pip install --quiet $CONSTRAINTS 'captum>=0.8.0' 2>/dev/null || true
    python -c "import captum
raise SystemExit(0 if tuple(int(p) for p in captum.__version__.split('.')[:2]) >= (0, 8) else 1)" 2>/dev/null \
        || echo "[setup.sh] WARNING: captum 0.8.0 or newer is missing — the two per-series LRP importance methods lose their rules after the first batch and raise 'Module of type Conv1d has no rule defined'"
fi
_install_if_missing lime lime
_install_if_missing boruta boruta

# --- Per-series and per-time-step input (samples x time steps x features) ---
# aeon: QUANT, catch22, the TSFresh wrapper and the Signature transform.
# tsai: the networks the per-series and per-time-step importance methods are
# measured on. tsfresh: the comprehensive feature set of the transformations
# into vectors. Versions are the three installed on the Mac where this code was
# written and measured (aeon 1.3.0, tsai 0.4.0, tsfresh 0.21.2); none of the
# three was declared anywhere before, so a ledger job importing any of them
# raised ModuleNotFoundError while the f41 jobs found them on
# PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs, which this file does not set.
# aeon 1.3.0 asks for numpy<2.3, pandas<2.4, scikit-learn<1.8 and scipy<1.16,
# so constraints.txt satisfies it as it stands.
_install_if_missing aeon 'aeon==1.3.0'
# tsai 0.4.0 asks for psutil>=6.1.0 and imbalanced-learn>=0.12.4, neither of
# which constraints.txt pins. imbalanced-learn is read by the federated
# undersampling (tests/experiments/federated/federated_helpers.py:762), so an
# upgrade of it could move a score that has nothing to do with this work. tsai
# therefore goes in without pip resolving its dependencies, and the two it
# imports at load time (fastai, pyts) are installed under the pins.
if ! python -c "import tsai" 2>/dev/null; then
    pip install --quiet $CONSTRAINTS 'fastai>=2.7.18' 'pyts>=0.13.0' 2>/dev/null || true
    pip install --quiet --no-deps 'tsai==0.4.0' 2>/dev/null || true
    python -c "import tsai" 2>/dev/null \
        || echo "[setup.sh] WARNING: tsai missing — the per-series and per-time-step networks the importance methods are measured on will not import"
fi
# tsfresh 0.21.2 asks for scipy>=1.14.0 on Python 3.10 and newer, and
# constraints.txt pins scipy==1.11.4 because a different scipy can move a
# vector score. pip refuses that pair outright, so tsfresh goes in without pip
# resolving its dependencies and its own dependencies are installed under the
# pins. Whether tsfresh 0.21.2 needs anything scipy 1.11.4 lacks is NOT
# CHECKED; the import below is what says so.
if ! python -c "import tsfresh" 2>/dev/null; then
    pip install --quiet $CONSTRAINTS 'stumpy>=1.11.1' 'statsmodels>=0.13' \
        'patsy>=0.4.1' pywavelets cloudpickle 'tqdm>=4.10.0' 'requests>=2.9.1' 2>/dev/null || true
    pip install --quiet --no-deps 'tsfresh==0.21.2' 2>/dev/null || true
    python -c "import tsfresh" 2>/dev/null \
        || echo "[setup.sh] WARNING: tsfresh missing — the comprehensive feature set of the transformations into vectors is unavailable"
fi

# --- Antibody ---
# pdbfixer FIRST, and it is not optional. ABodyBuilder2 imports its structure
# refinement step at module load, and that step imports pdbfixer, which imports
# openmm. With either missing, `import ImmuneBuilder` raises ModuleNotFoundError
# and every geometry feature is unavailable — that is what emptied the March
# structural geometry survey (15 datasets, no scores). It also defeats the
# _install_if_missing guard below, whose check is `import ImmuneBuilder`: the
# check fails on the missing pdbfixer, pip reports ImmuneBuilder already
# satisfied, and the run continues broken. Ordering the two lines fixes that.
# pdbfixer ships on conda-forge and GitHub; whether the PyPI name resolves
# varies by cluster, so try PyPI and fall back to the source repository.
_install_if_missing openmm openmm
if ! python -c "import pdbfixer" 2>/dev/null; then
    pip install --quiet $CONSTRAINTS pdbfixer 2>/dev/null || true
    python -c "import pdbfixer" 2>/dev/null \
        || pip install --quiet $CONSTRAINTS \
             'git+https://github.com/openmm/pdbfixer.git' 2>/dev/null || true
    python -c "import pdbfixer" 2>/dev/null \
        || echo "[setup.sh] WARNING: pdbfixer missing — ImmuneBuilder will not import, antibody geometry features unavailable"
fi
# ANARCI, same story one import further in: ABodyBuilder2 numbers every
# sequence before it predicts a structure, and that numbering is ANARCI.
# ANARCI itself shells out to hmmscan, so a missing HMMER binary breaks it even
# when the Python package installs. The check below names which of the two is
# absent instead of leaving a bare ModuleNotFoundError in the job log.
if ! python -c "import anarci" 2>/dev/null; then
    pip install --quiet $CONSTRAINTS anarci 2>/dev/null || true
    python -c "import anarci" 2>/dev/null \
        || pip install --quiet $CONSTRAINTS \
             'git+https://github.com/oxpig/ANARCI.git' 2>/dev/null || true
    if ! python -c "import anarci" 2>/dev/null; then
        if command -v hmmscan >/dev/null 2>&1; then
            echo "[setup.sh] WARNING: anarci missing (hmmscan is present) — ImmuneBuilder and antifold will not import, antibody geometry features unavailable"
        else
            echo "[setup.sh] WARNING: anarci missing AND no hmmscan on PATH — ANARCI needs HMMER; try 'module load HMMER' before setup.sh. ImmuneBuilder and antifold will not import."
        fi
    fi
fi
# pip can land hmmscan without an execute bit. `command -v` and shutil.which
# both then report it as absent while the OS still finds it and refuses with
# PermissionError, so the two symptoms disagree and neither names the cause.
# Restore the bit on any hmmscan on PATH that this user owns.
for _d in $(echo "$PATH" | tr ':' ' '); do
    if [ -f "$_d/hmmscan" ] && [ ! -x "$_d/hmmscan" ] && [ -O "$_d/hmmscan" ]; then
        chmod +x "$_d/hmmscan" 2>/dev/null \
            && echo "[setup.sh] hmmscan at $_d/hmmscan had no execute bit — restored"
    fi
done

# arc-login has an hmmscan without an execute bit. The htc compute nodes have
# none at all -- FileNotFoundError, not PermissionError, so the two nodes fail
# differently and neither is fixed by the loop above. pip does not ship the
# binary and no module is guaranteed on both clusters, so build HMMER once into
# the venv, which lives on /data/stat-cadd and is shared by every job.
if ! command -v hmmscan >/dev/null 2>&1; then
    module load HMMER 2>/dev/null || true
fi
if ! command -v hmmscan >/dev/null 2>&1; then
    _hmmer_prefix="${VIRTUAL_ENV:-$HOME/.local}"
    if [ -x "$_hmmer_prefix/bin/hmmscan" ]; then
        export PATH="$_hmmer_prefix/bin:$PATH"
    else
        echo "[setup.sh] hmmscan not found and no HMMER module — building HMMER 3.4 into $_hmmer_prefix (once, ~3 min)"
        _hmmer_build="${KIRBY_CACHE_DIR:-$HOME/.cache/kirby}/hmmer_build"
        mkdir -p "$_hmmer_build"
        (
            cd "$_hmmer_build" || exit 1
            [ -f hmmer-3.4.tar.gz ] || curl -sSL -o hmmer-3.4.tar.gz \
                http://eddylab.org/software/hmmer/hmmer-3.4.tar.gz || exit 1
            [ -d hmmer-3.4 ] || tar xzf hmmer-3.4.tar.gz || exit 1
            cd hmmer-3.4 || exit 1
            ./configure --prefix="$_hmmer_prefix" >/dev/null 2>&1 || exit 1
            make -j4 >/dev/null 2>&1 || exit 1
            make install >/dev/null 2>&1 || exit 1
        )
        if [ -x "$_hmmer_prefix/bin/hmmscan" ]; then
            export PATH="$_hmmer_prefix/bin:$PATH"
            echo "[setup.sh] HMMER built: $_hmmer_prefix/bin/hmmscan"
        else
            echo "[setup.sh] WARNING: could not build HMMER. ANARCI cannot number a sequence without hmmscan, so every antibody structure prediction will fail. Build log under $_hmmer_build"
        fi
    fi
fi

# ANARCI presses its HMM database at install time by running hmmpress. With no
# hmmscan on the machine at that moment the pressed files are never written,
# and ANARCI then fails on a database it cannot read rather than on a missing
# binary. Press it here if the .h3m is absent.
if command -v hmmpress >/dev/null 2>&1; then
    _anarci_hmm=$(python -c "
import os
try:
    import anarci
    d = os.path.join(os.path.dirname(anarci.__file__), 'dat', 'HMMs')
    p = os.path.join(d, 'ALL.hmm')
    print(p if os.path.exists(p) else '')
except Exception:
    print('')
" 2>/dev/null)
    if [ -n "$_anarci_hmm" ] && [ ! -f "${_anarci_hmm}.h3m" ]; then
        echo "[setup.sh] ANARCI's HMM database is unpressed — running hmmpress"
        hmmpress "$_anarci_hmm" >/dev/null 2>&1 \
            || echo "[setup.sh] WARNING: hmmpress failed on $_anarci_hmm"
    fi
fi

_install_if_missing ImmuneBuilder ImmuneBuilder

# `import anarci` succeeding proves nothing. ANARCI numbers a sequence by
# shelling out to the hmmscan binary, so with HMMER absent the import is clean,
# setup.sh prints "ImmuneBuilder OK", and every structure prediction then raises
# FileNotFoundError: 'hmmscan' in about 0.02 seconds. Jobs 8668608 and 8668609
# failed exactly that way: 3706 predictions in 8m39s, no structures, no reason
# in the log. So number a sequence here rather than importing one.
if python -c "import anarci" 2>/dev/null; then
    if ! python -c "
from anarci import number
r = number('EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS')
assert r and r[0], 'anarci returned no numbering'
" 2>/dev/null; then
        if command -v hmmscan >/dev/null 2>&1; then
            echo "[setup.sh] WARNING: anarci imports and hmmscan is on PATH, but numbering a known heavy chain failed — check the HMMER data files. Antibody structure prediction WILL fail on every sample."
        else
            echo "[setup.sh] WARNING: anarci imports but hmmscan is NOT on PATH, so numbering fails and antibody structure prediction WILL fail on every sample. Try 'module load HMMER' before setup.sh, or install HMMER into the environment."
        fi
    fi
fi
_install_if_missing antifold antifold
_install_if_missing antiberty antiberty
_install_if_missing ablang2 ablang2
_install_if_missing sentencepiece sentencepiece

# --- Misc ---
_install_if_missing xformers 'xformers==0.0.25'
_install_if_missing openpyxl 'openpyxl>=3.1.0'
_install_if_missing peft peft

# --- Noise detection and BO surrogates ---
# cleanlab: noise_helpers.cleanlab_suspicion (n32, n41). Missing on the server
# on 2026-10-08: n32 40 and n41 100 "No module named 'cleanlab'" errors. Its
# deps (numpy, sklearn, pandas, tqdm, termcolor) are already present.
_install_if_missing cleanlab 'cleanlab==2.9.0'
# gauche: s11's gauche_gp surrogate. Nothing installed it, so s11 recorded
# surrogate_unavailable:gauche_gp on every dataset. --no-deps because its
# declared deps pull jupyterlab, a pip rdkit wheel over the existing rdkit, and
# a newer gpytorch (1.15) and botorch (0.17) than the pinned ones. At import it
# needs only torch, gpytorch, rdkit and tqdm, all installed above.
if ! python -c "import gauche" 2>/dev/null; then
    pip install --quiet --no-deps 'gauche==0.1.6' 2>/dev/null || true
    python -c "from gauche.kernels.fingerprint_kernels.tanimoto_kernel import TanimotoKernel" 2>/dev/null \
        || echo "[setup.sh] WARNING: gauche does not import — s11 will record surrogate_unavailable:gauche_gp"
fi

# --- Label-noise injection (c10 noise-robustness) ---
# Private package (github.com/adpunt/noise_inject); not on PyPI, so the
# requirements pin alone never installs it on ARC. Clone + editable install,
# same precedent as CLAMP/MolE below. Runtime deps are only numpy/pandas/scipy
# (already locked), so --no-deps keeps the scientific stack untouched.
# The checkout is UPDATED on every setup, not only when the import fails. The
# earlier guard was `if ! python -c "import noiseInject"`, so once the package
# imported it was never touched again. That cost array 12906522 six of seven
# tasks on 2026-08-29: noise_spec.py had moved onto NoiseInjectorRegression.
# .from_condition (KIRBy c74aaf5, NoiseInject 1.0.0), the server's checkout
# still predated it, and every task died with AttributeError after building its
# representations.
NOISEINJECT_DIR="${SCRIPT_DIR}/src/noise_inject"
if [ ! -d "$NOISEINJECT_DIR" ]; then
    git clone --quiet https://github.com/adpunt/noise_inject.git "$NOISEINJECT_DIR" 2>/dev/null || true
fi
if [ -d "$NOISEINJECT_DIR/.git" ]; then
    git -C "$NOISEINJECT_DIR" pull --ff-only --quiet 2>/dev/null \
        || echo "[setup.sh] WARNING: could not fast-forward $NOISEINJECT_DIR — it may be stale"
fi
if [ -d "$NOISEINJECT_DIR" ]; then
    python -c "import noiseInject" 2>/dev/null \
        || pip install --quiet --no-deps $CONSTRAINTS -e "$NOISEINJECT_DIR" 2>/dev/null \
        || true
else
    echo "noiseInject not installed (label-noise experiments will fail). Clone manually:"
    echo "  git clone https://github.com/adpunt/noise_inject.git $NOISEINJECT_DIR"
    echo "  pip install --no-deps -e $NOISEINJECT_DIR"
fi
# Say WHICH copy every job is about to import and what version it is, so a stale
# install is visible at the top of the log instead of as a traceback hours in.
python - <<'PY' 2>/dev/null || echo "[setup.sh] WARNING: noiseInject does not import"
import numpy as np
import noiseInject as n
checks = []
if not hasattr(getattr(n, 'NoiseInjectorRegression', object), 'from_condition'):
    checks.append('no NoiseInjectorRegression.from_condition')
# Two defects fixed in noise_inject da5f841 (2026-09-17). Neither changes the
# version string and neither raises on import, so the from_condition check above
# cannot see them. A checkout that fails either one is stale, whatever it says
# its version is, and a `git pull --ff-only` that quietly failed above is the
# likeliest reason.
try:
    y = np.array([0, 0, 1, 1]); yn = np.array([1, 0, 1, 1])
    if n.NoiseInjectorClassification().get_per_class_flip_rates(y, yn) is None:
        checks.append('get_per_class_flip_rates returns None')
except Exception as e:
    checks.append(f'get_per_class_flip_rates raised {type(e).__name__}')
try:
    from noiseInject.metrics import calculate_noise_metrics
    _yt = np.linspace(0.0, 1.0, 40)
    _d = {0.0: _yt, 0.2: _yt + 0.2, 0.5: _yt + 0.5}
    calculate_noise_metrics(_yt, _d, y_noisy_dict=_d)
except Exception as e:
    checks.append(f'calculate_noise_metrics(y_noisy_dict=) raised {type(e).__name__}')
print(f"[setup.sh] noiseInject {getattr(n, '__version__', 'unknown')} "
      f"from {n.__file__}"
      + ("" if not checks else "  ** STALE: " + '; '.join(checks) + " **"))
PY

# --- Phase 3B: Molecular descriptors + reaction reps ---
_install_if_missing mordred mordredcommunity
_install_if_missing drfp drfp
_install_if_missing rxnfp rxnfp
_install_if_missing polaris polaris-lib
_install_if_missing map4 map4
_install_if_missing mol2vec mol2vec

# --- Phase 4A: Forward compatibility models ---
_install_if_missing minimol minimol
# MINT and MolE are git clones — only run once, not on every job:
#   git clone https://github.com/VarunUllanat/mint.git src/MINT && pip install -e src/MINT
#   wget https://huggingface.co/varunullanat2012/mint/resolve/main/mint.ckpt -P $KIRBY_MODELS_DIR/mint/
MOLE_DIR="${SCRIPT_DIR}/src/mole"
if ! python -c "import mole" 2>/dev/null; then
    if [ -d "$MOLE_DIR" ]; then
        pip install --quiet $CONSTRAINTS -e "$MOLE_DIR" 2>/dev/null || true
    else
        echo "MolE not installed. Clone manually:"
        echo "  git clone https://github.com/recursionpharma/mole_public.git $MOLE_DIR"
        echo "  pip install -e $MOLE_DIR"
        echo "  Download weights to \$KIRBY_MODELS_DIR/mole/ or ~/kirby_models/mole/"
    fi
fi

# Molecular reps: CLAMP, R-MAT
CLAMP_DIR="${SCRIPT_DIR}/src/clamp"
if [ ! -d "$CLAMP_DIR" ]; then
    echo "Installing CLAMP..."
    git clone --quiet https://github.com/ml-jku/clamp.git "$CLAMP_DIR" 2>/dev/null || true
    pip install --quiet $CONSTRAINTS -e "$CLAMP_DIR" 2>/dev/null || true
    pip install --quiet $CONSTRAINTS mhnreact 2>/dev/null || true
fi

# huggingmolecules (R-MAT) — clone locally, don't use git+https (hangs on auth)
HMOL_DIR="${SCRIPT_DIR}/src/huggingmolecules"
if ! python -c "import huggingmolecules" 2>/dev/null; then
    if [ -d "$HMOL_DIR" ]; then
        pip install --quiet $CONSTRAINTS -e "$HMOL_DIR/src" 2>/dev/null || true
    else
        echo "huggingmolecules not installed. Clone manually:"
        echo "  git clone https://github.com/gmum/huggingmolecules.git $HMOL_DIR"
        echo "  pip install -e $HMOL_DIR/src"
    fi
fi

# --- Packages requiring Python >=3.10 (Phase 4B) ---
if [ "${PY_MINOR:-9}" -ge 10 ]; then
    _install_if_missing unimol_tools unimol-tools
    _install_if_missing esm esm         # ESM-C, ESM3
    _install_if_missing boltz boltz     # Boltz-2
    # SaProt: uses transformers (HF) + ProstT5 — no extra install
fi

# PyG health check: detect broken C++ extensions (ABI mismatch from torch upgrades)
# _install_if_missing only checks Python import, which succeeds even with broken .so files.
# We test actual C++ ops — if they fail, warn but don't block (surveys work without PyG).
if python -c "import torch_cluster" 2>/dev/null; then
    if ! python -c "
import torch, torch_cluster
x = torch.randn(4, 3)
b = torch.zeros(4, dtype=torch.long)
torch_cluster.radius_graph(x, r=2.0, batch=b)
" 2>/dev/null; then
        echo "WARNING: PyG extensions have broken C++ binaries (ABI mismatch)."
        echo "  QM9 and DTA e2e comparison experiments will fail."
        echo "  Fix: bash fix_pyg.sh (from interactive GPU session)"
        echo "  Surveys and frozen reps still work fine."
    fi
fi

# Always succeed so && chains in SLURM wraps don't break
echo "[setup.sh] setup complete (full mode)"

_kirby_ledger_redirect
true
