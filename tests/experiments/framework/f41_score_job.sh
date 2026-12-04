#!/bin/bash
# Framework experiment f41, per-series scoring run for one dataset and one group of models.
# Settings she decided 2026-12-04: --combine cross, Gohr's Speck sizes, tsfresh "efficient".
# The time limit per fit is the last argument (seconds); it has no default.
# Attention pooling lines are written as "waiting on input" until its four settings are given.
# A job that hits the Slurm time limit loses nothing: submit the same line again and finished
# configurations are skipped.
#
#   sbatch f41_score_job.sh lsst networks 1800
#   sbatch f41_score_job.sh lsst others 1800
#SBATCH --clusters=htc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/data/stat-ecr/scat9264/grid_out/f41_score_%j.out

set -u
export PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export GRID_OUT_ROOT=/data/stat-ecr/scat9264/grid_out
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
export NUMBA_DISABLE_CUDA=1
PY=/data/stat-cadd/scat9264/py311-kirby/bin/python
cd /data/stat-ecr/scat9264/KIRBy/tests/experiments/framework
mkdir -p "$TMPDIR"

DS=$1
GROUP=$2
MAXS=$3
if [ "$GROUP" = networks ]; then
    MODELS=("DNN, flattened" "MLP (Wang 2017), flattened" "Attention pooling" "FCN" "ResNet" "Gohr ResNet"
            "Inception / InceptionTime" "LITE / LITETime" "LSTM" "GRU" "Transformer")
elif [ "$GROUP" = others ]; then
    MODELS=("TSF" "RISE" "STSF" "R-STSF" "CIF" "DrCIF" "QUANT" "quantiles (QUANT) + random forest"
            "tsfresh all + random forest" "TSF set + random forest" "tsfresh selected + random forest"
            "catch22 + random forest" "Signatures + random forest")
else
    echo "second argument must be networks or others"; exit 2
fi
echo "host $(hostname)  start $(date)  dataset $DS  group $GROUP  seconds per fit $MAXS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY f41_per_series_model_scores.py --combine cross --max-seconds-per-fit "$MAXS" --datasets "$DS" \
    --models "${MODELS[@]}" --speck-n-train 10000000 --speck-n-test 1000000 \
    --tsfresh-selected-features efficient --out-name "scores_${DS}_${GROUP}.jsonl"
echo "end $(date)"
