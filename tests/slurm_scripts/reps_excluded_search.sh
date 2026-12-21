#!/bin/bash
# One fourth search: the full space, no pruning, with mordred, graph_kernel and
# dimenetpp left out of the candidate list. The pretraining unit reads the
# blueprint this writes, for the same prediction task and outer fold.
#
# Written 2026-12-18 because the same search submitted with `sbatch --wrap` died
# twice: a long single-quoted script pasted into a terminal picked up newlines,
# which split the `export` once and `python -u` from its script path once.
#
# Submit (check the partitions first with
# `bash tests/slurm_scripts/where_to_submit.sh --fits 8 64G`):
#   sbatch --clusters=htc -p short,medium,long --time=11:59:00 \
#       --cpus-per-task=8 --mem=64G -J logd_f0_reps_excl \
#       -o /data/stat-ecr/scat9264/papers/logd_f0_reps_excluded_%j.out \
#       tests/slurm_scripts/reps_excluded_search.sh logd 0
#
# A rerun after a wall timeout resumes: every configuration already scored is in
# the result cache and is not computed again.
set -u

DS="${1:?usage: reps_excluded_search.sh <dataset> <fold> [n_folds]}"
FOLD="${2:?usage: reps_excluded_search.sh <dataset> <fold> [n_folds]}"
NF="${3:-5}"

REPO="${KIRBY_REPO:-/data/stat-ecr/scat9264/KIRBy}"
cd "$REPO" || exit 2
export KIRBY_SKIP_INSTALLS="${KIRBY_SKIP_INSTALLS:-1}"
. ./setup.sh

# The three settings of this search. plan.REPS_EXCLUDED_REPS is the same list and
# pretraining.py refuses a result whose environment said anything else.
export KIRBY_SEARCH_SPACE=full
export KIRBY_SEARCH_PRUNING=none
export KIRBY_SEARCH_REPS_EXCLUDE=mordred,graph_kernel,dimenetpp
export PYTHONWARNINGS=ignore

echo "reps-excluded search ${SLURM_JOB_ID:-local} cluster ${SLURM_CLUSTER_NAME:-?} node $(hostname)"
echo "  cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?}MB  $(date -Iseconds)"
echo "  commit $(git rev-parse --short HEAD)  dataset ${DS}  fold ${FOLD} of ${NF}"
echo "  KIRBY_CACHE_DIR=${KIRBY_CACHE_DIR:-unset}"
echo "  space=${KIRBY_SEARCH_SPACE} pruning=${KIRBY_SEARCH_PRUNING} left out=${KIRBY_SEARCH_REPS_EXCLUDE}"

T0=$(date +%s)
python -u tests/experiments/orchestrate/search_unit.py "$DS" --fold "$FOLD" --n-folds "$NF"
STATUS=$?
echo "finished with status ${STATUS} after $(( ($(date +%s) - T0) / 60 )) minutes  $(date -Iseconds)"
exit "$STATUS"
