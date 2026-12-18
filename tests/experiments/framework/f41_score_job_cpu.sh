#!/bin/bash
# Framework experiment f41, per-series scoring run on the arc cluster (CPU only, no GPU line).
# For models that never use a GPU: CIF, DrCIF, STSF. Otherwise identical to f41_score_job.sh.
# Settings she decided 2026-12-04: --combine cross, Gohr's Speck sizes, tsfresh "efficient".
# No per-fit limit: the whole job finishes within 47 hours of fitting (48 h Slurm limit); every fit
# gets the time left divided by the fits left (her decision 2026-12-04: "get rid of per fit time limits").
# Attention pooling copies FCN's training settings (her decision 2026-12-04).
# Submitting the same line again skips finished configurations.
#
# Arguments: dataset, model group, number of parts N, this job's part (0 to N-1). Each part runs every
# N-th configuration, so N jobs share one dataset and group and each fit gets about N times more time.
#   sbatch f41_score_job_cpu.sh lsst networks 10 0      (then parts 1 to 9)
#   sbatch f41_score_job_cpu.sh crop model:CIF 4 0      (one model in its own jobs)
#SBATCH --clusters=arc
#SBATCH --partition=medium,long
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
# setup.sh thread settings (the job never sources setup.sh): numba 1 thread, OpenMP the allocated cores,
# so joblib workers x numba threads do not oversubscribe the 8 cores
export NUMBA_NUM_THREADS=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data/stat-cadd/scat9264/py311-kirby/bin/python
cd /data/stat-ecr/scat9264/KIRBy/tests/experiments/framework
mkdir -p "$TMPDIR"

DS=$1
GROUP=$2
PARTS=${3:?number of parts}
PART=${4:?part number, 0 to parts-1}
if [ "$GROUP" = networks ]; then
    MODELS=("DNN, flattened" "MLP (Wang 2017), flattened" "Attention pooling" "FCN" "ResNet" "Gohr ResNet"
            "Inception / InceptionTime" "LITE / LITETime" "LSTM" "GRU" "Transformer")
elif [ "$GROUP" = others ]; then
    MODELS=("TSF" "RISE" "STSF" "R-STSF" "CIF" "DrCIF" "QUANT" "quantiles (QUANT) + random forest"
            "tsfresh all + random forest" "TSF set + random forest" "tsfresh selected + random forest"
            "catch22 + random forest" "Signatures + random forest")
elif [ "${GROUP#model:}" != "$GROUP" ]; then
    MODELS=("${GROUP#model:}")       # one model, e.g. model:CIF or "model:Transformer"
else
    echo "second argument must be networks, others or model:NAME"; exit 2
fi
GROUP_TAG=$(printf '%s' "$GROUP" | tr ' :/,()' '______')
echo "host $(hostname)  start $(date)  dataset $DS  group $GROUP  part $PART of $PARTS  job budget 47 hours"
$PY f41_per_series_model_scores.py --combine cross --job-hours 47 --datasets "$DS" \
    --models "${MODELS[@]}" --speck-n-train 10000000 --speck-n-test 1000000 \
    --tsfresh-selected-features efficient --parts "$PARTS" --part "$PART" --out-name "scores_${DS}_${GROUP_TAG}_part${PART}of${PARTS}.jsonl"
echo "end $(date)"
