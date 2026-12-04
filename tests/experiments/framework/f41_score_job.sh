#!/bin/bash
# Framework experiment f41, per-series scoring run for one dataset and one group of models.
# Settings she decided 2026-12-04: --combine cross, Gohr's Speck sizes, tsfresh "efficient".
# No per-fit limit: the whole job finishes within 47 hours of fitting (48 h Slurm limit); every fit
# gets the time left divided by the fits left (her decision 2026-12-04: "get rid of per fit time limits").
# Attention pooling copies FCN's training settings (her decision 2026-12-04).
# Submitting the same line again skips finished configurations.
#
#   sbatch f41_score_job.sh lsst networks
#   sbatch f41_score_job.sh lsst others
#SBATCH --clusters=htc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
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
echo "host $(hostname)  start $(date)  dataset $DS  group $GROUP  job budget 47 hours"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY f41_per_series_model_scores.py --combine cross --job-hours 47 --datasets "$DS" \
    --models "${MODELS[@]}" --speck-n-train 10000000 --speck-n-test 1000000 \
    --tsfresh-selected-features efficient --out-name "scores_${DS}_${GROUP}.jsonl"
echo "end $(date)"
