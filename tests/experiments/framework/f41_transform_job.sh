#!/bin/bash
# Framework experiment f41, transform-to-vector scoring run (f41_transform_to_vector_scores.py) for one
# dataset and one feature scaling. Settings she decided 2026-12-04, quoted in F41_SERVER_RUN.md:
# a 47-hour budget per job (no per-fit limit), Gohr's Speck sizes, tsfresh "efficient", both feature scalings,
# windows of 6, 12 and 36 months (bonds, option panel), FI-2010 at 40 and at 144 features.
# The number of lagged targets has NO value from her yet: it is the fourth argument onward and the
# job stops without it (per-time-step datasets only; per-series datasets ignore it).
#
# Arguments: dataset, scaling, FI-2010 feature count (40 for other datasets), number of parts N, this
# job's part (0 to N-1), then the target lags (per-time-step datasets only).
#   sbatch f41_transform_job.sh lsst train_zscore 40 1 0      (per-series: the scaling is not used)
#   sbatch f41_transform_job.sh fi2010 train_zscore 144 4 0 <target lags ...>
#SBATCH --clusters=htc
#SBATCH --partition=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/data/stat-ecr/scat9264/grid_out/f41_transform_%j.out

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
shift 5
LAGS=("$@")
case "$SCALING" in train_zscore|train_robust_zscore_clip3) ;; *) echo "second argument: train_zscore or train_robust_zscore_clip3"; exit 2;; esac
case "$DS" in lsst|crop|robo6|speck5|speck6|speck7) LAGARGS=() ;;
    *) if [ ${#LAGS[@]} -eq 0 ]; then echo "per-time-step dataset $DS needs the number of lagged targets (no value decided)"; exit 2; fi
       LAGARGS=(--target-lags "${LAGS[@]}") ;;
esac
# per-series datasets: the transform script does not scale them, so one job per dataset, scaling ignored
case "$DS" in lsst|crop|robo6|speck5|speck6|speck7) NAME="scores_${DS}" ;; *) NAME="scores_${DS}_${SCALING}" ;; esac
[ "$DS" = fi2010 ] && NAME="${NAME}_${FEAT}features"
NAME="${NAME}_part${PART}of${PARTS}"
echo "host $(hostname)  start $(date)  dataset $DS  scaling $SCALING  fi2010 features $FEAT  target lags ${LAGS[*]:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY f41_transform_to_vector_scores.py --datasets "$DS" --job-hours 47 \
    --speck-n-train 10000000 --speck-n-test 1000000 --tsfresh-selected-features efficient \
    --feature-scaling "$SCALING" --fi2010-features "$FEAT" --window-bonds-options 6 12 36 \
    "${LAGARGS[@]}" --parts "$PARTS" --part "$PART" --out-name "${NAME}.jsonl"
echo "end $(date)"
