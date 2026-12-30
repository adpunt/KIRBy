#!/usr/bin/env bash
# RUN CHECK keeps the earlier search report. Opening work needs named experiments.
print_first_experiment_usage() {
    echo "Preview the search report with RUN CHECK, or check RUN --only c04 s01 [--apply]." >&2
    echo "Name the experiments you reviewed. C01 requires its own name and result." >&2
    echo "For MoleculeACE include opig_moleculeace_cliff_check and --moleculeace-check with the private directory." >&2
    exit 2
}
[[ $# -ge 2 ]] || print_first_experiment_usage
run=$(cd -- "$1" && pwd -P) || exit 2
if [[ ! -f "$run/RUN_SETTINGS.json" || ! -d "$run/logs" || -L "$run/logs" ]]; then
    echo "Check the production run." >&2
    exit 2
fi
shift
if [[ "$1" == --only ]]; then
    [[ $# -ge 2 ]] || print_first_experiment_usage
else
    [[ $# == 1 && "$1" != -* ]] || print_first_experiment_usage
    check=$(cd -- "$1" && pwd -P) || exit 2
    if [[ ! -f "$check/RUN_SETTINGS.json" || "$run" -ef "$check" ]]; then
        echo "Check the separate search directory." >&2
        exit 2
    fi
fi
cd "$(dirname "$0")/../.." || exit 1
export KIRBY_SKIP_INSTALLS=1
source ./setup.sh || exit 1
export PYTHONPATH="$PWD/src:$PWD/tests"
set -o pipefail
report=$(mktemp "$run/logs/first_experiments_XXXXXXXX") || exit 1
echo "Full report $report"

if [[ "$1" == --only ]]; then
    python3 -Bu tests/slurm_scripts/papers_first_experiments.py --run "$run" "$@" 2>&1 |
        tee -a "$report"
    exit $?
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
