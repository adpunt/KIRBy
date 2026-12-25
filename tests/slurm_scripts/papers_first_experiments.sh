#!/usr/bin/env bash
# Run from the production checkout after reviewing the independent results.
# Opening the same experiments twice is safe. The report only previews searches.
if [[ $# -lt 2 || $# -gt 3 || ( $# == 3 && "${3:-}" != --apply ) ]]; then
    echo "Expected RUN CHECK [--apply]" >&2
    exit 2
fi
run=$(cd -- "$1" && pwd -P) || exit 2
check=$(cd -- "$2" && pwd -P) || exit 2
if [[ ! -f "$run/RUN_SETTINGS.json" || ! -d "$run/logs" ||
      ! -f "$check/RUN_SETTINGS.json" || "$run" -ef "$check" ]]; then
    echo "Check the production run and the separate hERG Ki directory." >&2
    exit 2
fi
cd "$(dirname "$0")/../.." || exit 1
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh || exit 1
export PYTHONPATH="$PWD/src:$PWD/tests"
set -o pipefail
report=$(mktemp "$run/logs/first_experiments_XXXXXXXX") || exit 1
echo "Full report $report"

if [[ "${3:-}" == --apply ]]; then
    ledger=tests/experiments/papers/ledger.py
    {
        python3 -Bu "$ledger" --run "$run" paper2-start --only c01 c04 --apply &&
        python3 -Bu "$ledger" --run "$run" paper3-start --only s01 --apply
    } 2>&1 | tee -a "$report" || {
        echo "Opening stopped. Check which experiments opened above. No jobs submitted." >&2
        exit 1
    }
fi

# Show each affected task. Keep the known errors from all 15 antibody folds
# in the full report and include the other saved errors in the short output.
python3 -Bu tests/slurm_scripts/papers_tonight.py --run "$run" --worker-repo "$PWD" \
    --check "$check" --fast-uncapped --scores --track 2>&1 |
    tee -a "$report" | awk '
      /^Failed \| / {
          task=$3
          step=$5
          known=(step=="search_pruned" && task ~ /^(ginkgo_acsins|ginkgo_hic|abcov_kd)$/)
          if (known) print "Failed |", task, "|", step, "| see full report"
          else print
          next
      }
      /^  Saved error \| / {if (!known) print task, step, $0; next}
      /^Paper [23] \| / && /calculations missing from this plan|outside the current plan/ {print; next}
      /^Check [^ ]+ [^ ]+ \| .* \| TIMEOUT \| / {timeouts++; next}
      /^(Code |Check |Active jobs|Main searches recorded|Verified |Invalid |Incompatible |Now |First experiments after|Rebuild \||Production |With both searches|PRODUCTION_PREVIEW=)/ {print; next}
      /^(hERG Ki \||  Final comparison|The four hERG|Work changed|Private check|MoleculeACE \||MOLECULEACE_CHECK=|  Uncovered|Estimate after updating|Cannot |Progress \||  [^ ]+ \| (capped|uncapped) fold|Paused \|)/ {print}
      END {if (timeouts) print "Earlier jobs at their time limit |", timeouts}
    ' || {
        tail -n 12 "$report" >&2
        echo "The report stopped. Check the error above and $report before adding work." >&2
        exit 1
    }
