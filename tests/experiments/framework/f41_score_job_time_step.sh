#!/bin/bash
# Framework experiment f41, per-time-step scoring run for one dataset, one feature scaling and
# (FI-2010 only) one feature count. Settings she decided 2026-12-04, quoted in F41_SERVER_RUN.md:
# --combine cross, --tree-values table, a 47-hour budget per job (no per-fit limit),
# --validation-share 0.2 (option panel), windows of 6, 12 and 36 months (bonds, option panel),
# FI-2010 at 40 and at 144 features, and both feature scalings.
# Attention pooling copies FCN's training settings (her decision 2026-12-04).
# Submitting the same line again skips finished configurations.
#
# Arguments: dataset, scaling, FI-2010 feature count (40 or 144; give 40 for other datasets), number of
# parts N, this job's part (0 to N-1). Each part runs every N-th configuration.
#   sbatch f41_score_job_time_step.sh lobench train_zscore 40 10 0
#   sbatch f41_score_job_time_step.sh fi2010 train_robust_zscore_clip3 144 10 0
#SBATCH --clusters=htc
#SBATCH --partition=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/data/stat-ecr/scat9264/grid_out/f41_score_time_step_%j.out

set -u
export PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export GRID_OUT_ROOT=/data/stat-ecr/scat9264/grid_out
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
export NUMBA_DISABLE_CUDA=1
# setup.sh thread settings (the job never sources setup.sh): numba 1 thread, OpenMP the allocated cores,
# so joblib workers x numba threads do not oversubscribe the 8 cores
export NUMBA_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data/stat-cadd/scat9264/py311-kirby/bin/python
cd /data/stat-ecr/scat9264/KIRBy/tests/experiments/framework
mkdir -p "$TMPDIR"

DS=$1
SCALING=$2
FEAT=${3:?FI-2010 feature count, 40 or 144 (40 for other datasets)}
PARTS=${4:?number of parts}
PART=${5:?part number, 0 to parts-1}
# her cuts of 2026-12-09: FI-2010 endpoints 10 and 100 events (tasks 0 4), option panel ret_daily only
# (task 1), MASTER label horizon 5 days only; every other dataset has one endpoint
TASKS=()
[ "$DS" = fi2010 ] && TASKS=(--tasks 0 4)
[ "$DS" = option_panel ] && TASKS=(--tasks 1)
case "$SCALING" in train_zscore|train_robust_zscore_clip3) ;; *) echo "second argument: train_zscore or train_robust_zscore_clip3"; exit 2;; esac
NAME="scores_${DS}_${SCALING}"
[ "$DS" = fi2010 ] && NAME="${NAME}_${FEAT}features"
NAME="${NAME}_part${PART}of${PARTS}"
echo "host $(hostname)  start $(date)  dataset $DS  scaling $SCALING  fi2010 features $FEAT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY f41_per_time_step_model_scores.py --combine cross --job-hours 47 --datasets "$DS" \
    --tree-values table --feature-scaling "$SCALING" --fi2010-features "$FEAT" \
    --validation-share 0.2 --window-bonds-options 6 12 36 --parts "$PARTS" --part "$PART" \
    ${TASKS[@]+"${TASKS[@]}"} --master-label-horizons 5 --out-name "${NAME}.jsonl"
echo "end $(date)"
