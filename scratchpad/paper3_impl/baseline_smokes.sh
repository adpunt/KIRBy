#!/bin/bash
# Baseline before any Paper 3 implementation change (step 2 of the workflow in
# PAPER3_IMPLEMENTATION/06_brief_for_the_implementing_chat.md).
# Records what today's code produces, so section G can compare.
# Every log goes to Seagate. Each smoke is time-boxed; a slow one is recorded, not shrunk.

set -u
cd /Users/apunt/repos/KIRBy
OUT="${1:?output folder}"
mkdir -p "$OUT"

export PYTHONPATH=src:tests:tests/experiments
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 KIRBY_LGBM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export TMPDIR=/Volumes/seagate/paper3_impl_2026-12-16/tmp
mkdir -p "$TMPDIR"

BOX="${BOX:-2400}"

# macOS has no `timeout`, so the box is a watchdog that kills the child.
run_one () {
  local name="$1"; shift
  local log="$OUT/$name.log"
  local t0 t1 rc pid wpid
  t0=$(date +%s)
  echo "START $name $(date -u +%H:%M:%S)" >> "$OUT/summary.txt"
  "$@" > "$log" 2>&1 &
  pid=$!
  ( sleep "$BOX"; kill -TERM "$pid" 2>/dev/null; sleep 20; kill -KILL "$pid" 2>/dev/null ) &
  wpid=$!
  wait "$pid"; rc=$?
  kill "$wpid" 2>/dev/null
  t1=$(date +%s)
  echo "$name rc=$rc seconds=$((t1-t0))" >> "$OUT/summary.txt"
  echo "DONE  $name rc=$rc seconds=$((t1-t0))"
}

run_one papers_ledger_tests  python3 -m pytest tests/test_papers_ledger.py -x -q -p no:cacheprovider
run_one smoke_n43  python3 tests/experiments/noise/_smoke_n43.py
run_one smoke_n45  python3 tests/experiments/noise/_smoke_n45.py
run_one smoke_n46  python3 tests/experiments/noise/_smoke_n46.py
run_one smoke_n47  python3 tests/experiments/noise/_smoke_n47.py
run_one smoke_n44  python3 tests/experiments/noise/_smoke_n44.py
run_one smoke_grouped_flip  python3 tests/experiments/noise/_smoke_grouped_flip.py
run_one smoke_cliff_definitions  python3 tests/experiments/cliffs/_smoke_definitions.py
run_one smoke_cliff_binary_hybrid  python3 tests/experiments/cliffs/_smoke_binary_hybrid.py
run_one smoke_cliff_units  python3 tests/experiments/cliffs/_smoke_units.py
run_one smoke_cliff_heldout_agreement  python3 tests/experiments/cliffs/_smoke_held_out_and_agreement.py
run_one smoke_cliff_cleanup_error  python3 tests/experiments/cliffs/_smoke_cleanup_and_error_split.py

echo "ALL DONE $(date -u +%H:%M:%S)" >> "$OUT/summary.txt"
