#!/usr/bin/env bash
# Run from the checkout used by the waiting Papers jobs. Read the requested
# revision in a separate checkout before moving the production branch.
set -o pipefail
stop_install() {
    printf 'Stopped | %s\n' "$*" >&2
    exit 1
}
[[ $# == 3 && "$1" == --install && "$2" =~ ^[0-9a-f]{40}$ ]] ||
    stop_install "Expected --install COMMIT RUN"
version=$2
run=$(cd -- "$3" && pwd -P) || stop_install "Check the Papers run path"
[[ -f "$run/RUN_SETTINGS.json" && -d "$run/logs" ]] || stop_install "Check the production Papers run"
repo=$(pwd -P)
[[ "$(git rev-parse --show-toplevel)" == "$repo" ]] || stop_install "Run from the top of the production checkout"
start=$(git rev-parse HEAD) || stop_install "Cannot read the installed revision"
check_production() {
    [[ "$(git branch --show-current)" == similarity-metrics-study &&
       "$(git rev-parse HEAD)" == "$start" ]] || stop_install "Production branch or revision changed"
    git diff --quiet HEAD -- && git diff --cached --quiet HEAD -- || {
        git --no-pager status --short --branch -uno
        stop_install "Tracked files have local edits. Keep them and check the output above."
    }
}
check_production
git merge-base --is-ancestor "$version" FETCH_HEAD || stop_install "Check the fetched branch and requested revision"
if git merge-base --is-ancestor "$start" "$version"; then
    target=$version
elif git merge-base --is-ancestor "$version" "$start" && git diff --quiet "$version" HEAD -- . ':(exclude)*.md'; then
    target=$start
else
    stop_install "The production code differs from the reviewed update. No downgrade or merge attempted."
fi

preview="${run%/*}/preview_$version"
if [[ ! -e "$preview" ]]; then
    git worktree add -q --detach "$preview" "$version" || stop_install "Could not prepare the checked revision"
fi
check_preview() {
    [[ ! -L "$preview" && "$(git -C "$preview" rev-parse --show-toplevel)" == "$preview" &&
       "$(git -C "$preview" rev-parse HEAD)" == "$version" ]] &&
        git -C "$preview" diff --quiet HEAD -- &&
        git -C "$preview" diff --quiet --cached HEAD -- ||
        stop_install "Check the separate copy at $preview"
}
check_preview
report=$(mktemp "$run/logs/install_check_XXXXXXXX") || stop_install "Cannot create the check log"
printf 'Production %s | checking %s\nFull report %s\n' "${start:0:8}" "${version:0:8}" "$report"
(
    cd "$preview" || exit 1
    export KIRBY_SKIP_INSTALLS=1
    source ./setup.sh || exit 1
    export PYTHONPATH="$PWD/src:$PWD/tests"
    python3 -Bu tests/slurm_scripts/papers_tonight.py --run "$run" --worker-repo "$repo" \
        --original-folds --details
) 2>&1 | tee "$report" | awk '
    /^  / && !keep {next}
    !/^  / {keep=($0 ~ /^(Failed, no automatic retry|Check saved results|Missing from plan|Job status unconfirmed|Waiting for other requirements) [|]/)}
    {print}
' || stop_install "The check failed. Production is unchanged. See $report"
grep -q '^Original pruned folds | ' "$report" &&
    grep -q '^Preview only\. No settings, results or jobs changed\.$' "$report" ||
    stop_install "The verification report is incomplete. Production is unchanged."
check_preview
check_production
if [[ "$target" != "$start" ]]; then
    git merge -q --ff-only "$target" || stop_install "Could not fast-forward the production checkout"
fi
[[ "$(git rev-parse HEAD)" == "$target" ]] && git diff --quiet "$version" -- . ':(exclude)*.md' ||
    stop_install "Check the installed revision and tracked files"
printf 'Installed | %s | %s\n' "${target:0:8}" "$repo"
echo "Waiting jobs will read this checkout. Existing jobs may still use earlier code."
echo "No experiment opened, result changed or job submitted."
