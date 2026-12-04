#!/bin/bash
# Framework experiment f41, transform-to-vector scoring run (f41_transform_to_vector_scores.py) for one
# dataset and one feature scaling. Settings she decided 2026-12-04, quoted in F41_SERVER_RUN.md:
# 3,600 s per transformation or fit, Gohr's Speck sizes, tsfresh "efficient", both feature scalings,
# windows of 6, 12 and 36 months (bonds, option panel), FI-2010 at 40 and at 144 features.
# The number of lagged targets has NO value from her yet: it is the fourth argument onward and the
# job stops without it (per-time-step datasets only; per-series datasets ignore it).
#
#   sbatch f41_transform_job.sh lsst train_zscore      (per-series: one job; the scaling is not used)
#   sbatch f41_transform_job.sh fi2010 train_zscore 144 <target lags ...>
#SBATCH --clusters=htc
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/data/stat-ecr/scat9264/grid_out/f41_transform_%j.out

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
SCALING=$2
FEAT=${3:-40}
shift 3 2>/dev/null || shift $#
LAGS=("$@")
case "$SCALING" in train_zscore|train_robust_zscore_clip3) ;; *) echo "second argument: train_zscore or train_robust_zscore_clip3"; exit 2;; esac
case "$DS" in lsst|crop|robo6|speck5|speck6|speck7) LAGARGS=() ;;
    *) if [ ${#LAGS[@]} -eq 0 ]; then echo "per-time-step dataset $DS needs the number of lagged targets (no value decided)"; exit 2; fi
       LAGARGS=(--target-lags "${LAGS[@]}") ;;
esac
# per-series datasets: the transform script does not scale them, so one job per dataset, scaling ignored
case "$DS" in lsst|crop|robo6|speck5|speck6|speck7) NAME="scores_${DS}" ;; *) NAME="scores_${DS}_${SCALING}" ;; esac
[ "$DS" = fi2010 ] && NAME="${NAME}_${FEAT}features"
echo "host $(hostname)  start $(date)  dataset $DS  scaling $SCALING  fi2010 features $FEAT  target lags ${LAGS[*]:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY f41_transform_to_vector_scores.py --datasets "$DS" --max-seconds-per-fit 3600 \
    --speck-n-train 10000000 --speck-n-test 1000000 --tsfresh-selected-features efficient \
    --feature-scaling "$SCALING" --fi2010-features "$FEAT" --window-bonds-options 6 12 36 \
    "${LAGARGS[@]}" --out-name "${NAME}.jsonl"
echo "end $(date)"
