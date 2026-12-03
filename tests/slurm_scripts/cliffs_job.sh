#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=47:59:00
#SBATCH --partition=medium
#SBATCH --output=/data/stat-ecr/scat9264/cliff_logs/%x_%j.out

# One queued job for the activity-cliff study: one dataset, at one outer fold
# count. Written 2026-12-03 on Adelaide's request to queue these instead of
# running them in interactive sessions ("Instead of interactive sessions, can
# you help me queue up all of these on ARC?"). Her standing rule is srun only
# and no sbatch; this file exists because she asked for the queued form.
#
# WHY NOT worker.sh. Every cliff unit sits in the papers ledger's paper3 step
# with the noise units (papers/plan.py paper_units, STEPS). A worker can only
# take them once paper3 is open in <run>/RUN_SETTINGS.json, and opening it
# releases that step on every dataset, which starts the noise run. Her brief
# says the noise suite does not run. So this job calls run_dataset.py directly
# and touches no ledger step.
#
#   WHAT=cliffs  the four cliff units on one dataset, in dependency order,
#                in one python process (cliff_sets, definition_agreement,
#                error_by_cliff_status, cliff_aware_cleanup). Feeds TBD3,
#                TBD5 and TBD6. Output: /data/stat-ecr/scat9264/cliff_<NF>fold
#   WHAT=tbd2    the eight-hybrid comparison on one dataset, which is a
#                separate script and is not in run_dataset.py's cliffs
#                category. Feeds TBD2. Output:
#                /data/stat-ecr/scat9264/cliff_tbd2_<NF>fold
#
# Submit, from /data/stat-ecr/scat9264/KIRBy after a git pull:
#   sbatch -J cl_herg --export=ALL,DS=herg_ki,NF=3,WHAT=cliffs tests/slurm_scripts/cliffs_job.sh
#
# NF IS NOT IN THE RESUME KEY. cliffs_helpers.run_all writes
# config['n_splits'] = DEFAULT_N_FOLDS (5) whenever the caller passes no
# n_splits, and that is the number input_fingerprint records, while the folds
# are actually built by noise_outer_folds, which reads KIRBY_NOISE_N_FOLDS. So
# a file written at 3 folds and a run at 1 fold carry the same fingerprint and
# the second one resumes the first one's numbers. That is why the output
# directory carries NF in its name: two fold counts never share a file.
set -uo pipefail

: "${DS:?set DS to one dataset, e.g. --export=ALL,DS=herg_ki,NF=3,WHAT=cliffs}"
: "${NF:?set NF to the outer fold count}"
: "${WHAT:?set WHAT to cliffs or tbd2}"

REPO="${KIRBY_REPO:-/data/stat-ecr/scat9264/KIRBy}"
cd "$REPO" || exit 2
export KIRBY_SKIP_INSTALLS="${KIRBY_SKIP_INSTALLS:-1}"
. ./setup.sh
export KIRBY_LGBM_THREADS="${KIRBY_LGBM_THREADS:-1}"
export PYTHONWARNINGS=ignore
export KIRBY_NOISE_N_FOLDS="$NF"

echo "cliffs job ${SLURM_JOB_ID:-local} cluster ${SLURM_CLUSTER_NAME:-?} node $(hostname)"
echo "  cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?}MB  $(date -Iseconds)"
echo "  commit $(git rev-parse --short HEAD)  dataset ${DS}  folds ${NF}  what ${WHAT}"
echo "  KIRBY_CACHE_DIR=${KIRBY_CACHE_DIR:-unset}"

T0=$(date +%s)
case "$WHAT" in
  cliffs)
    OUT="/data/stat-ecr/scat9264/cliff_${NF}fold"
    mkdir -p "$OUT"
    python -u tests/experiments/run_dataset.py cliffs "$DS" --output "$OUT"
    RC=$?
    ;;
  tbd2)
    OUT="/data/stat-ecr/scat9264/cliff_tbd2_${NF}fold"
    mkdir -p "$OUT"
    python -u tests/experiments/cliffs/hybrid_metric_scores.py \
        --datasets "$DS" --n-folds "$NF" --repetitions 3 --output-dir "$OUT"
    RC=$?
    ;;
  *)
    echo "cliffs_job: WHAT must be cliffs or tbd2, got '${WHAT}'"
    exit 2
    ;;
esac

SECS=$(( $(date +%s) - T0 ))
case "$RC" in
  0) STATUS=ok ;;
  124) STATUS=timeout ;;
  137) STATUS=killed_9_oom_or_wall ;;
  139) STATUS=segfault ;;
  *) STATUS=failed ;;
esac
echo "=== ${WHAT} ${DS} folds=${NF} exit=${RC} ${STATUS} ${SECS}s  out=${OUT}"
exit "$RC"
