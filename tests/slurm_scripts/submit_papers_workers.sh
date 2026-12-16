#!/bin/bash
# Submit N identical Papers 2 and 3 worker jobs (runbook/PAPERS.md), staggered by KW_STAGGER seconds each (default 10).
#
#   bash tests/slurm_scripts/submit_papers_workers.sh N [worker args] -- [sbatch flags]
#
# Check starts with queue_ledgers.py check before choosing a partition and wall.
# The launcher verifies the exact request with sbatch --test-only before submitting.
# Use --stage search_pruned, search_fast, search_full or search_reps_excluded
# when requesting one search.
#
# Defaults when the sbatch flags leave them out: --time=47:59:00
# --cpus-per-task=8 --mem=64G --exclude=htc-g011 --job-name=kp. Pass --mem=128G (and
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
exclude=htc-g011
read_exclude=0
for x in "$@"; do
    if [ "$read_exclude" = 1 ]; then
        [ "$x" = htc-g011 ] || exclude="$exclude,$x"
        read_exclude=0
        continue
    fi
    if [ "$x" = "--" ]; then seen=1; continue; fi
    if [ $seen = 0 ]; then WARGS+=("$x"); continue; fi
    case "$x" in
        --account|--account=*|-A*) echo "Use the default Slurm association." >&2; exit 2;;
        --exclude=htc-g011|-xhtc-g011) continue;;
        --exclude|-x) read_exclude=1; continue;;
        --exclude=*) exclude="$exclude,${x#--exclude=}"; continue;;
        -x*) exclude="$exclude,${x#-x}"; continue;;
    esac
    SFLAGS+=("$x")
done
if [ "$read_exclude" = 1 ]; then echo "Missing nodes to exclude." >&2; exit 2; fi
has() { for f in "${SFLAGS[@]:-}"; do case "$f" in "$1"*) return 0;; esac; done; return 1; }
has --time || has -t || SFLAGS+=(--time=47:59:00)
has --cpus-per-task || has -c || SFLAGS+=(--cpus-per-task=8)
has --mem || SFLAGS+=(--mem=64G)
# htc-g011 stops and restarts jobs about every four hours (WORKERS.md (in git history), 2026-11-02).
SFLAGS+=("--exclude=$exclude")
NAME=kp
set +u; NW=${#WARGS[@]}; set -u        # an empty array trips set -u on older bash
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
