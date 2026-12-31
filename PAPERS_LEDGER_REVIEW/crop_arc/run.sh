#!/bin/bash
# Use the original checked ARC package for a private fit or a read-only preview.
set -eo pipefail
umask 077
base=/data/stat-ecr/scat9264
repo="$base/KIRBy"
archive="$base/cropCheck.SjSMfekc/code.tgz"
rev=$1
mode=${2:-fit}
[[ $# -le 2 && ( "$mode" == fit || "$mode" == preview ) ]] || { echo "Use fit or preview."; exit 1; }
[[ "$rev" =~ ^[a-f0-9]{8,40}$ && -n ${SLURM_JOB_ID:-} && $(hostname -s) == arc-c* ]] ||
    { echo "Use an ARC interactive session with the checked revision."; exit 1; }
state=$(squeue -h -j "$SLURM_JOB_ID" -o '%P %T' | xargs)
[[ "$state" == 'interactive RUNNING' ]] || { echo "Use a running interactive job."; exit 1; }
squeue -j "$SLURM_JOB_ID" -o '%i %P %T %L %C %m %N'
test -f "$archive" || { echo "Missing the verified Crop archive at $archive"; exit 1; }

# Pasting twice cannot start two checks of the same fit.
proof="$base/papers/crop_024a03b6_e000c114"
mkdir -p "$proof"
exec 9>"$proof/check.lock"
flock -n 9 || { echo "The Crop check is already running. See $proof"; exit 1; }
if [[ "$mode" == preview ]]; then
    prior="$proof/fit.8Mmwka5V"
    [[ -s "$prior/review.json" && -s "$proof/passed" ]] &&
        grep -Fqx "Private report $prior/report.log" "$proof/passed" ||
        { echo "Check the saved result from ARC 14441923. No fit started."; exit 1; }
elif [[ -s "$proof/passed" && -s "$proof/recovery" ]]; then
    cat "$proof/recovery"
    cat "$proof/passed"
    echo "Previous check. No fit started."
    exit 0
fi
work=$(mktemp -d "$proof/$mode.XXXXXXXX")
echo "Private Crop check $work"
cd "$work"
mkdir code tmp xdg mpl numba cache hf torch
cp "$archive" code.tgz
echo '024a03b64a3cbe0d6247f3a0beb841d93d22d99fc9603ce90231fc6499a04c7d  code.tgz' | sha256sum --quiet -c -
tar -xzf code.tgz -C code
(
    cd code
    echo '47b61615c6bad2fc6b5c9c3e91482f7ad54aa2c989a66fbeff7f1c83556b661d  FILES.sha256' | sha256sum --quiet -c -
    sha256sum --quiet -c FILES.sha256
)
git --no-pager -C "$repo" show "$rev:PAPERS_LEDGER_REVIEW/crop_arc/requests.json" > requests.json
git --no-pager -C "$repo" show "$rev:PAPERS_LEDGER_REVIEW/crop_arc/check.py" > check.py
reader=code/tests/experiments/papers/sweep_intake.py
test ! -e "$reader"
git --no-pager -C "$repo" show "$rev:tests/experiments/papers/sweep_intake.py" > "$reader"
echo "9de77f40a227ff3970472ac5f7936a416467486c651c27889d2a0ceae5116ba6  $reader" | sha256sum --quiet -c -
source /data/stat-cadd/scat9264/py311-kirby/bin/activate
unset KW_RUNNER_CMD KIRBY_PAPERS_RUN KIRBY_PAPERS_GPU KIRBY_VIEW_REQUEST KIRBY_RUN KIRBY_JOB_MEMORY_GB KIRBY_CROP_CHECK_DIR
export PYTHONPATH="$work/code/tests:$work/code/tests/experiments:$work/code/src:$work/code/src/noise_inject:/data/stat-cadd/scat9264/grid_pkgs"
export PYTHONDONTWRITEBYTECODE=1 KIRBY_CROP_TEST_TRAIN_ONLY=1 KIRBY_CROP_REQUIRE_REGISTERED=1
export GRID_DATA_ROOT="$base/grid_data" KIRBY_BENCHMARKS_DIR="$base/grid_data/benchmarks_protocol"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_DISABLE_CUDA=1
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/xdg" MPLCONFIGDIR="$work/mpl" NUMBA_CACHE_DIR="$work/numba"
export KIRBY_CACHE_DIR="$work/cache" HF_HOME="$work/hf" TORCH_HOME="$work/torch"
source code/memory.sh > memory.log || { cat memory.log; exit 1; }
cat memory.log
if [[ "$mode" == preview ]]; then
    git --no-pager -C "$repo" show "$rev:PAPERS_LEDGER_REVIEW/crop_arc/first.py" > first.py
    python3 -BuP first.py "$prior" > report.log 2>&1 ||
        { tail -12 report.log; echo "Check $work/report.log"; exit 1; }
    cat report.log
    exit 0
fi
# The earlier two-tree comparison stays separate from the 200-tree check.
prior="$base/cropCheck.SjSMfekc/retry.bzcOHFF6/results/test_archive_train_workers0/archive_train_recovery"
if python3 -BuP check.py --recovery "$prior" > recovery.log 2>&1 && grep '^Crop recovery | ' recovery.log > recovery.txt; then
    echo "Recovery report $work/recovery.log" >> recovery.txt
    mv recovery.txt "$proof/recovery"
    cat "$proof/recovery"
else
    echo "Earlier recovery result unverified. See $work/recovery.log"
    tail -5 recovery.log
fi
if [[ -s "$proof/passed" ]]; then
    cat "$proof/passed"
    echo "Previous check. No fit started."
    exit 0
fi
python3 -BuP check.py > report.log 2>&1 || {
    tail -20 report.log
    if [[ -f worker.log ]]; then tail -10 worker.log; fi
    echo "Private report $work/report.log"
    exit 1
}
test -s review.json
{
    grep -E '^(Checked 660|ARC |Private check only)' report.log
    echo "Private report $work/report.log"
} > success.txt
mv success.txt "$proof/passed"
cat "$proof/passed"
