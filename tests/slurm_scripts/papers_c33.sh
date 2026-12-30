#!/bin/bash
# Read a saved run using the named checkout in a separate directory.
# Usage in an ARC interactive shell from the KIRBy repository
# bash tests/slurm_scripts/papers_c33.sh REVISION RUN [--budget-times] [TASK ...]
set -e -o pipefail
if [[ ${SLURM_CLUSTER_NAME:-} != arc || ${SLURM_JOB_PARTITION:-} != interactive ||
      ! ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]; then
    echo "Use an ARC interactive allocation. No files read." >&2
    exit 1
fi
if [[ ! ${1:-} =~ ^[0-9a-f]{8,40}$ || ${2:-} != /* ||
      ! -f "$2/RUN_SETTINGS.json" || ! -f "$2/ledger.json" ]]; then
    echo "Supply a commit ID and the absolute path of the Papers run." >&2
    exit 1
fi
revision=$(git --no-pager rev-parse --verify "$1^{commit}")
run=$(cd "$2" && pwd -P)
shift 2
mode=()
if [[ ${1:-} == --budget-times ]]; then
    mode+=(--budget-times)
    shift
fi
if (( $# )); then mode+=(--task "$@"); else mode+=(--all); fi
umask 077
directory=$(mktemp -d "$(dirname "$run")/c33_preview.XXXXXXXX")
echo "Read-only C33 preview | $revision | $directory"
git --no-pager archive --format=tar "$revision" -- setup.sh \
    'src/kirby/*.py' 'tests/experiments/*.py' \
    tests/experiments/decided_grid.json tests/experiments/cliffs/CLIFF_SETTINGS.json \
    tests/experiments/blueprint_transfer_pairs.txt tests/slurm_scripts/papers_first_checks.py \
    | tar -xf - -C "$directory"
cd "$directory"
# Never inherit a production worker, a local budget override or a different checkout.
for name in ${!KIRBY_@}; do unset "$name"; done
export KIRBY_SKIP_INSTALLS=1 KIRBY_NO_REDIRECT=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$directory" CUDA_VISIBLE_DEVICES=""
source ./setup.sh >environment.log 2>&1 || { cat environment.log >&2; exit 1; }
export PYTHONPATH="$directory/src:$directory/tests:$directory"
echo "Preview log | $directory/report.log"
python3 -Bu -P tests/experiments/papers/preview_c33.py --run "$run" "${mode[@]}" 2>&1 | tee report.log
