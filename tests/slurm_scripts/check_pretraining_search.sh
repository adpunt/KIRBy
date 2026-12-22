#!/bin/bash
# Run in an interactive allocation. Production settings and claims stay unchanged.
: "${SLURM_JOB_ID:?Use an interactive allocation}"
: "${NEW_RUN:?Set NEW_RUN to the production Papers folder}"
cd "$(dirname "$0")/../.." || exit 2
export KIRBY_SKIP_INSTALLS=1 KIRBY_LEDGER_MANAGED=1
. ./setup.sh
set -eu
# The ledger creates its own directory. Reserve only the parent for this attempt.
attempt=$(mktemp -d "${NEW_RUN%/}_pretraining_check_${SLURM_JOB_ID}.XXXXXXXX")
check="$attempt/run"
echo "Commit $(git rev-parse --short HEAD) | isolated check $check"
python -Bu tests/experiments/papers/ledger.py --run "$check" worker-smoke \
    --source "$NEW_RUN" --datasets logd --check-searches pretraining_searches
export KIRBY_PAPERS_RUN="$check"
export KW_SLEEP=0
unset KIRBY_VIEW_REQUEST KIRBY_RUN
run_check() {
    local step="$1" unit="$2" status=0
    local log="$check/logs/logd__${step}__${unit}.log"
    bash tests/slurm_scripts/papers_worker.sh --run "$check" --dataset logd \
        --stage "$step" --unit "$unit" --no-sync --max-units 1 --unit-timeout 600 || status=$?
    if [ -f "$log" ]; then
        tail -n 16 "$log"
    fi
    if [ "$status" -ne 0 ]; then return "$status"; fi
    python -B - "$check" "$step" "$unit" <<'CHECK'
import sys
from pathlib import Path
sys.path.insert(0, 'tests/slurm_scripts')
from see_every_kind import papers_ledger, paper_status
root, step, unit = sys.argv[1:]
word, detail = paper_status(papers_ledger(Path(root)), 'logd', step, unit)
print(step, word, detail)
raise SystemExit(int(word != 'FINISHED'))
CHECK
}
run_check reps reps
run_check pretraining_searches search_f0
