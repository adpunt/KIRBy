#!/bin/bash
# Submit N identical Papers 2 and 3 worker jobs (runbook/PAPERS.md), staggered by KW_STAGGER seconds each (default 10).
#
#   bash tests/slurm_scripts/submit_papers_workers.sh N [worker args] -- [sbatch flags]
#
# Check starts with queue_ledgers.py check before choosing a partition and wall.
# The launcher verifies the exact request with sbatch --test-only before submitting.
# Use --stage search_pruned, search_fast or search_reps_excluded
# when requesting one search.
#
# Defaults when the sbatch flags leave them out: --time=47:59:00
# --cpus-per-task=8 --mem=64G --job-name=kp. HTC also excludes htc-g011. Pass --mem=128G (and
# --cpus-per-task=12 on htc at 10 GB/core, 16 on arc at 8 GB/core) for a
# batch meant for the big datasets; a 64G worker never takes one of those.
# Slurm uses the default billing association. Read where_to_submit.sh --fits first.
# DRY=1 prints the sbatch lines and submits nothing.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
N="${1:?usage: submit_papers_workers.sh N [worker args] -- [sbatch flags]}"; shift
[[ "$N" =~ ^[1-9][0-9]*$ ]] || { echo "Request a positive number of jobs." >&2; exit 2; }
WARGS=(); SFLAGS=()
seen=0
cluster=
gpu=0
named_gpu=0
exclude=
pending=
add_exclusions() {
    local node
    local -a nodes
    IFS=, read -r -a nodes <<< "$1"
    for node in "${nodes[@]}"; do
        if [ -n "$node" ] && [ "$node" != htc-g011 ]; then
            exclude="${exclude:+$exclude,}$node"
        fi
    done
}
for x in "$@"; do
    if [ -n "$pending" ]; then
        if [ "$pending" = cluster ]; then cluster="$x"
        elif [ "$pending" = gres ]; then SFLAGS+=("--gres=$x"); [[ "$x" != *gpu* ]] || gpu=1
        else add_exclusions "$x"
        fi
        pending=
        continue
    fi
    if [ "$x" = "--" ]; then seen=1; continue; fi
    if [ $seen = 0 ]; then WARGS+=("$x"); continue; fi
    case "$x" in
        --account|--account=*|-A*) echo "Use the default Slurm association." >&2; exit 2;;
        --clusters|-M) pending=cluster; continue;;
        --clusters=*) cluster="${x#--clusters=}"; continue;;
        -M*) cluster="${x#-M}"; continue;;
        --exclude|-x) pending=exclude; continue;;
        --exclude=*) add_exclusions "${x#--exclude=}"; continue;;
        -x*) add_exclusions "${x#-x}"; continue;;
        --gres) pending=gres; continue;;
        --gres=*gpu*|--gpus|--gpus=*|--gpus-per-*|-G*) gpu=1;;
    esac
    SFLAGS+=("$x")
done
if [ -n "$pending" ]; then echo "Missing value for $pending." >&2; exit 2; fi
# Match queue_ledgers.py. A stale submission environment can pin a job to a node.
for option in ${!SBATCH_@}; do unset "$option"; done
unset KIRBY_PAPERS_GPU KIRBY_VIEW_REQUEST
set +u; NW=${#WARGS[@]}; set -u        # an empty array trips set -u on older bash
if (( gpu )); then
    cluster="${cluster:-htc}"
    if [ "$cluster" != htc ]; then echo 'A GPU job needs HTC.' >&2; exit 2; fi
    # worker.py restricts a GPU allocation to the reps step and its single
    # reps unit. Match argparse's abbreviations before requesting a start.
    for ((i = 0; i < NW; i++)); do
        arg="${WARGS[$i]}"
        case "${arg%%=*}" in
            --da|--dat|--data|--datas|--datase|--dataset)
                if (( named_gpu )) || [ "$N" != 1 ]; then
                    echo "Request one GPU job for one prediction task." >&2
                    exit 2
                fi
                named_gpu=1
                ;;
            --st|--sta|--stag|--stage|--unit)
                if [[ "$arg" == *=* ]]; then value="${arg#*=}"
                else value="${WARGS[$((i+1))]:-}"
                fi
                if [ "$value" != reps ]; then
                    echo 'A Papers GPU worker accepts only --stage reps and --unit reps.' >&2
                    exit 2
                fi
                ;;
            --d|--s|--u|--un|--uni)
                # --dry-run, --sleep and --unit-timeout share these prefixes.
                echo "Ambiguous GPU worker option ${arg%%=*}. Use the full option name." >&2
                exit 2
                ;;
        esac
    done
    export KIRBY_PAPERS_GPU=1
else
    cluster="${cluster:-arc}"
fi
case "$cluster" in
    arc) ;;
    htc) exclude="htc-g011${exclude:+,$exclude}";;
    *) echo "Choose one measured cluster with --clusters=arc or --clusters=htc." >&2; exit 2;;
esac
SFLAGS=("--clusters=$cluster" ${SFLAGS[@]+"${SFLAGS[@]}"})
has() { for f in "${SFLAGS[@]:-}"; do case "$f" in "$1"*) return 0;; esac; done; return 1; }
has --time || has -t || SFLAGS+=(--time=47:59:00)
has --cpus-per-task || has -c || SFLAGS+=(--cpus-per-task=8)
has --mem || SFLAGS+=(--mem=64G)
if [ -n "$exclude" ]; then SFLAGS+=("--exclude=$exclude"); fi
if (( named_gpu )); then
    for option in "${SFLAGS[@]}"; do
        case "${option%%=*}" in
            --ar*|-a*|--job-n*|-J*|--export*|--wrap|--nodel*|-w*|:)
                echo "A named GPU build needs one worker with the ledger job name and export." >&2
                exit 2
                ;;
        esac
    done
    # A dry preview can run without a ledger or Slurm. Real submissions
    # reserve the same build as queue_ledgers.py on both clusters.
    if [ "${DRY:-0}" != 1 ]; then
        exec python3 -B -c '
import sys
sys.path.insert(0, sys.argv[1])
import papers_views, queue_ledgers
papers_views.submit_named_gpu(queue_ledgers, sys.argv[2:])
' "$HERE" "${WARGS[@]}" -- "${SFLAGS[@]}"
    fi
fi
NAME=kp
for ((i = 0; i < NW; i++)); do
    [ "${WARGS[$i]}" = "--dataset" ] && NAME="kp_${WARGS[$((i+1))]//:/_}"
done
has --job-name || has -J || SFLAGS+=(--job-name="$NAME")
if [ "${DRY:-0}" != 1 ]; then mkdir -p logs/papers_workers || exit 1; fi
has --output || SFLAGS+=(--output="logs/papers_workers/%x_%j.out")
for ((i = 0; i < N; i++)); do
    SLEEP=$((i * ${KW_STAGGER:-10}))     # 90 s before the lock fix of 2026-10-06; KW_STAGGER sets it
    CMD=(sbatch --parsable "${SFLAGS[@]}" --export=ALL,KW_SLEEP=$SLEEP "$HERE/papers_worker.sh" ${WARGS[@]+"${WARGS[@]}"})
    if [ "${DRY:-0}" = 1 ]; then echo "${CMD[*]}"; continue; fi
    if [ "$i" = 0 ]; then
        # All jobs request the same cluster, partition, resources and wall.
        if ! estimate=$(sbatch --test-only "${CMD[@]:2}" 2>&1) ||
           ! [[ "$estimate" =~ to[[:space:]]start[[:space:]]at[[:space:]][0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2} ]]; then
            echo "No verified start time. Nothing submitted. $estimate" >&2
            exit 1
        fi
        echo "$estimate"
    fi
    if ! JID=$("${CMD[@]}"); then
        echo "FAILED: ${CMD[*]}" >&2
        exit 1
    fi
    echo "submitted $JID  sleep ${SLEEP}s  ${WARGS[*]+"${WARGS[*]}"}"
done
