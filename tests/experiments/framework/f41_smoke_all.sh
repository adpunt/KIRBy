#!/bin/bash
# Framework experiment f41: smoke run of the three scripts on every dataset the server check did not
# cover. A smoke run uses a few hundred samples, 1 epoch and 5 trees: it only checks that every model's
# code runs on each dataset. Scores from it mean nothing. Run inside an interactive GPU session:
#   bash f41_smoke_all.sh
# Each script is stopped after 30 minutes. At the end, every line that is not ok / skipped /
# exceeded_time_box is printed.
set -u
export PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export GRID_OUT_ROOT=/data/stat-ecr/scat9264/grid_out
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
export NUMBA_DISABLE_CUDA=1
PY=/data/stat-cadd/scat9264/py311-kirby/bin/python
cd /data/stat-ecr/scat9264/KIRBy/tests/experiments/framework
mkdir -p "$TMPDIR" "$GRID_OUT_ROOT/f41_smoke_logs"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG=$GRID_OUT_ROOT/f41_smoke_logs/smoke_all_$STAMP
echo "host $(hostname)  $(nvidia-smi --query-gpu=name --format=csv,noheader)  logs $LOG.*"

timeout 30m $PY f41_per_series_model_scores.py --smoke --combine one_at_a_time \
    --datasets crop robo6 speck5 --speck-n-train 10000000 --speck-n-test 1000000 \
    --tsfresh-selected-features efficient --out-name smoke_all_per_series_$STAMP.jsonl \
    > $LOG.per_series.log 2>&1
echo "per-series: exit $?"

timeout 30m $PY f41_per_time_step_model_scores.py --smoke --combine one_at_a_time \
    --datasets lobench qlib_csi300_alpha158 master_last_day master_window_8d corporate_bonds option_panel \
    --out-name smoke_all_per_time_step_$STAMP.jsonl > $LOG.per_time_step.log 2>&1
echo "per-time-step: exit $?"

# --target-lags 1 only lets the smoke start; it is not a value for the real run
timeout 30m $PY f41_transform_to_vector_scores.py --smoke \
    --datasets crop lobench corporate_bonds option_panel --tsfresh-selected-features efficient \
    --feature-scaling train_zscore --fi2010-features 40 --window-bonds-options 6 --target-lags 1 \
    --out-name smoke_all_transform_$STAMP.jsonl > $LOG.transform.log 2>&1
echo "transform: exit $?"

echo "== lines that are not ok, skipped or exceeded_time_box (exit 124 above = stopped at 30 minutes)"
for f in $LOG.per_series.log $LOG.per_time_step.log $LOG.transform.log; do
    echo "-- $f"
    grep -E "error|Error|Traceback|waiting_on_input|killed" "$f" | tail -30
done
