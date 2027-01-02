#!/bin/bash
# The one Papers 2 and 3 job script (Papers 2 and 3 ledger, runbook/PAPERS.md).
# Same shape as worker.sh: the sbatch line gives cluster, partition, time,
# CPUs and memory; any arguments go to tests/experiments/papers/worker.py.
#
#   sbatch --clusters=htc --exclude=htc-g011 -p medium,long --time=47:59:00 --cpus-per-task=8 --mem=64G \
#          --job-name=kp tests/slurm_scripts/papers_worker.sh
#
# KW_SLEEP      seconds to wait before the first claim (submit_papers_workers.sh sets it)
# KIRBY_PAPERS_RUN  the run root; default tests/results/CURRENT_PAPERS
# The job name starts with kp, never x_/opig_/pc_, so setup.sh never redirects
# it to the old experiments' worker. No git pull here: pull on the login node.
set -uo pipefail
# The shell can return to login after an allocation expires. Check the host
# before setup or the first claim, even if an old Slurm variable remains.
node=$(hostname) || exit 2
if [[ "$node" =~ ^(arc|htc)-login[0-9]*([.]|$) ]]; then
    preview=0
    for argument in "$@"; do
        [[ "$argument" == --dry-run ]] && preview=1
    done
    if [[ "$preview" == 0 || -n "${KIRBY_VIEW_REQUEST:-}" ]]; then
        echo 'Login node. Start the Papers worker inside a compute allocation. No work claimed.' >&2
        exit 2
    fi
fi
REPO="${KIRBY_REPO:-/data/stat-ecr/scat9264/KIRBy}"
[ -d "$REPO" ] || REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO" || exit 2
export KIRBY_SKIP_INSTALLS="${KIRBY_SKIP_INSTALLS:-1}"
. ./setup.sh
export KIRBY_LGBM_THREADS="${KIRBY_LGBM_THREADS:-1}"
export PYTHONWARNINGS=ignore
if [ -n "${KIRBY_VIEW_REQUEST:-}" ]; then
    python -u tests/slurm_scripts/papers_views.py "$@" || exit 1
fi
echo "papers job ${SLURM_JOB_ID:-local} cluster ${SLURM_CLUSTER_NAME:-?} node $node cpus ${SLURM_CPUS_PER_TASK:-?}${SLURM_MEM_PER_NODE:+ mem ${SLURM_MEM_PER_NODE}MB}  $(date)"
# Match ledger.resolve_run. An interactive --run overrides both defaults.
papers_requested_run_path() {
    local requested="${KIRBY_PAPERS_RUN:-}"
    if [[ -z "$requested" && -f tests/results/CURRENT_PAPERS ]]; then
        requested=$(cat tests/results/CURRENT_PAPERS)
    fi
    while (( $# )); do
        case "$1" in
            --run) shift; requested="${1:-}" ;;
            --run=*) requested="${1#--run=}" ;;
        esac
        shift || break
    done
    if [[ -n "$requested" && "$requested" != /* ]]; then
        requested="$PWD/$requested"
    fi
    printf '%s' "${requested:-unset}"
}
echo "commit $(git rev-parse --short HEAD)  run $(papers_requested_run_path "$@")"
exec python -u tests/experiments/papers/worker.py --sleep "${KW_SLEEP:-0}" "$@"
