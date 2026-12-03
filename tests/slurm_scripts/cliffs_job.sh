#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:59:00
#SBATCH --partition=medium,long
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
#   WHAT=mace30  her own cliff definitions against MoleculeACE's own
#                per-molecule flag, on all 30 of their targets, which is one
#                script over a folder of targets and takes no DS or NF.
#                Her words, 2026-12-03: "include it, all 30". The 30 CSVs are
#                at /data/stat-ecr/scat9264/moleculeace_benchmark and the 30
#                npz at /data/stat-ecr/scat9264/moleculeace_reps, both counted
#                on 2026-12-03. Queued and not run in an interactive session
#                because moleculeace_agreement.py's own note records 8.8 hours
#                on one core for all 30, and a first attempt died on a 4-hour
#                wall after 14 targets. Output:
#                /data/stat-ecr/scat9264/cliff_tbd6_mace30
#   WHAT=tbd2    the eight-hybrid comparison on one dataset, which is a
#                separate script and is not in run_dataset.py's cliffs
#                category. Feeds TBD2. Output:
#                /data/stat-ecr/scat9264/cliff_tbd2_<NF>fold
#
# Submit, from /data/stat-ecr/scat9264/KIRBy after a git pull:
#   sbatch --account=stat-cadd -J cl_herg --export=ALL,DS=herg_ki,NF=3,WHAT=cliffs tests/slurm_scripts/cliffs_job.sh
#   sbatch --account=stat-cadd -J cl_mace30 --export=ALL,WHAT=mace30 tests/slurm_scripts/cliffs_job.sh
#
# RESOURCES, from where_to_submit.sh run by her on 2026-12-03. --fits 8 64G:
# every partition reports 8 GB per core, a MEM-FOOTPRINT of 9 cores for this
# shape, and medium FITS-NOW on 66 of its 262 nodes, so 64 GB over 8 cores ties
# up one core more than it asks for and still places. --best-cluster-account:
# "arc stat-cadd", which is the login node's own cluster, so no --clusters flag;
# the account is worth passing because arc's two differ, stat-cadd FairShare
# 0.1360 against stat-ecr 0.1002. medium's wall limit is 2 days and long's is
# 30, they share the same nodes (1,930 idle CPUs each), and short cannot hold
# this wall at all (12 hours). The wall here is 1 day: every measured piece is
# hours, not days, and a shorter wall backfills into gaps a 2-day one cannot.
#
# NF IS NOT IN THE RESUME KEY. cliffs_helpers.run_all writes
# config['n_splits'] = DEFAULT_N_FOLDS (5) whenever the caller passes no
# n_splits, and that is the number input_fingerprint records, while the folds
# are actually built by noise_outer_folds, which reads KIRBY_NOISE_N_FOLDS. So
# a file written at 3 folds and a run at 1 fold carry the same fingerprint and
# the second one resumes the first one's numbers. That is why the output
# directory carries NF in its name: two fold counts never share a file.
set -uo pipefail

: "${WHAT:?set WHAT to cliffs, tbd2 or mace30}"
if [ "$WHAT" != "mace30" ]; then
  : "${DS:?set DS to one dataset, e.g. --export=ALL,DS=herg_ki,NF=3,WHAT=cliffs}"
  : "${NF:?set NF to the outer fold count}"
fi
DS="${DS:-moleculeace30}"
NF="${NF:-0}"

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
  mace30)
    OUT="/data/stat-ecr/scat9264/cliff_tbd6_mace30"
    MACE_CSVS="/data/stat-ecr/scat9264/moleculeace_benchmark"
    MACE_REPS="/data/stat-ecr/scat9264/moleculeace_reps"
    mkdir -p "$OUT"
    python -u tests/experiments/cliffs/moleculeace_agreement.py \
        --data-dir "$MACE_CSVS" --rep-dir "$MACE_REPS" --output "$OUT"
    RC=$?
    ;;
  *)
    echo "cliffs_job: WHAT must be cliffs, tbd2 or mace30, got '${WHAT}'"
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
