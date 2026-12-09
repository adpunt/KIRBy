#!/bin/bash
# Framework experiment: smoke run of one script on one dataset, as a queued job (few hundred samples,
# 1 epoch, 5 trees; checks only that every model's code runs; the scores mean nothing).
#   sbatch f41_smoke_one.sh per_series speck5
#   sbatch f41_smoke_one.sh per_time_step qlib_csi300_alpha158
#   sbatch f41_smoke_one.sh transform option_panel
# The log ends with every line that is an error, waiting on input, or killed.
#SBATCH --clusters=htc
#SBATCH --partition=short,medium,long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/stat-ecr/scat9264/grid_out/f41_smoke_logs/smoke_%x_%j.out

set -u
export PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export GRID_OUT_ROOT=/data/stat-ecr/scat9264/grid_out
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
export NUMBA_DISABLE_CUDA=1
PY=/data/stat-cadd/scat9264/py311-kirby/bin/python
cd /data/stat-ecr/scat9264/KIRBy/tests/experiments/framework
mkdir -p "$TMPDIR"
SCRIPT=$1
DS=$2
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$GRID_OUT_ROOT/f41_smoke_logs/smoke_${SCRIPT}_${DS}_$STAMP.log
echo "host $(hostname)  $(nvidia-smi --query-gpu=name --format=csv,noheader)  script $SCRIPT  dataset $DS  log $LOG"
case "$SCRIPT" in
  per_series)
    timeout 210m $PY f41_per_series_model_scores.py --smoke --combine one_at_a_time --datasets "$DS" \
        --speck-n-train 10000000 --speck-n-test 1000000 --tsfresh-selected-features efficient \
        --out-name smoke_${DS}_$STAMP.jsonl > "$LOG" 2>&1 ;;
  per_time_step)
    timeout 210m $PY f41_per_time_step_model_scores.py --smoke --combine one_at_a_time --datasets "$DS" \
        --out-name smoke_${DS}_$STAMP.jsonl > "$LOG" 2>&1 ;;
  transform)
    # --target-lags 1 only lets the smoke start; it is not a value for the real run
    timeout 210m $PY f41_transform_to_vector_scores.py --smoke --datasets "$DS" \
        --tsfresh-selected-features efficient --feature-scaling train_zscore --fi2010-features 40 \
        --window-bonds-options 6 --target-lags 1 --speck-n-train 10000000 --speck-n-test 1000000 \
        --out-name smoke_${DS}_$STAMP.jsonl > "$LOG" 2>&1 ;;
  *) echo "first argument: per_series, per_time_step or transform"; exit 2 ;;
esac
echo "exit $? (124 = stopped at 210 minutes before finishing)"
echo "result lines written: $(grep -cE '^[a-z0-9_]+ \||^\[[0-9]+/' "$LOG")"
echo "== errors, waiting on input, killed:"
grep -E "error|Error|Traceback|waiting_on_input|killed" "$LOG" | tail -40
