#!/bin/bash
# Framework experiment f41, timing only. Measures seconds per fit (networks: seconds per epoch) on the
# server GPU for one dataset, so --max-seconds-per-fit can be worked out. Writes timing_ / crash_check_
# files only; the score files are never touched. Not results.
#
# Submit one job per dataset, from tests/experiments/framework on the login node:
#   sbatch f41_timing_job.sh per_series lsst
#   sbatch f41_timing_job.sh per_time_step fi2010 40
#SBATCH --clusters=htc
#SBATCH --partition=short,medium,long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/data/stat-ecr/scat9264/grid_out/f41_timing_%j.out

set -u
export PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export GRID_OUT_ROOT=/data/stat-ecr/scat9264/grid_out
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
export NUMBA_DISABLE_CUDA=1
PY=/data/stat-cadd/scat9264/py311-kirby/bin/python
cd /data/stat-ecr/scat9264/KIRBy/tests/experiments/framework
mkdir -p "$TMPDIR"
echo "host $(hostname)  start $(date)  args $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

SCRIPT=$1
DS=$2
if [ "$SCRIPT" = per_series ]; then
    # every configuration under one_at_a_time at full size; networks stopped after 90 s of training,
    # other models after 300 s; seconds per epoch are written for the networks
    $PY f41_per_series_model_scores.py --crash-check --datasets "$DS" --rss-limit-gb 60 \
        --speck-n-train 10000000 --speck-n-test 1000000 --tsfresh-selected-features efficient
elif [ "$SCRIPT" = per_time_step ]; then
    FEAT=${3:-40}
    # --feature-scaling train_zscore here is for timing only (scaling does not change fit time);
    # it is not a decision for the scoring run
    $PY f41_per_time_step_model_scores.py --timing-run --datasets "$DS" --combine one_at_a_time \
        --max-seconds-per-fit 120 --tree-values table --feature-scaling train_zscore \
        --fi2010-features "$FEAT" --out-name "timing_${DS}_${FEAT}.jsonl"
else
    echo "first argument must be per_series or per_time_step"; exit 2
fi
echo "end $(date)"
