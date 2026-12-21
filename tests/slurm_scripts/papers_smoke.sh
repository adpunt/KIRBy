#!/bin/bash
# Check exactly one isolated worker unit in an allocated batch job.
set -uo pipefail
if [[ -z "${SLURM_JOB_ID:-}" || ( $# -ne 5 &&
      ( $# -ne 6 || ! "${6:-}" =~ ^--retry-timeout=[0-9a-f]{64}$ ) ) ]]; then
    echo "Expected a Slurm allocation and RUN DATASET STEP UNIT SECONDS" >&2
    exit 2
fi
repo="${KIRBY_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$repo" || exit 2
require_gpu="${KIRBY_PAPERS_GPU:-}"
for name in "${!KIRBY_@}" "${!KW_@}"; do
    unset "$name" || exit 2
done
if [[ "$require_gpu" == 1 ]]; then export KIRBY_PAPERS_GPU=1; fi
export KIRBY_SKIP_INSTALLS=1 KIRBY_LEDGER_MANAGED=1
. ./setup.sh || exit 2
export KIRBY_LGBM_THREADS=1 PYTHONWARNINGS=ignore KIRBY_PAPERS_RUN="$1"
echo "Papers check job $SLURM_JOB_ID cluster ${SLURM_CLUSTER_NAME:-?} partition ${SLURM_JOB_PARTITION:-?} node $(hostname)"
echo "commit $(git rev-parse --short HEAD) run $1 dataset $2 step $3 unit $4 timeout $5 seconds"
exec python -u tests/slurm_scripts/papers_smoke.py "$@"
