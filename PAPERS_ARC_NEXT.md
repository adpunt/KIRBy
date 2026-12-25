# Start the checked experiments on ARC

**Use this block once on the ARC login node.** Leave any separate check running. The block updates the code that waiting jobs will use. It opens three experiments for the prediction tasks that have their inputs.

- Paper 2 compares single views in C01 and checks the effect of feature importance on distances in C04.
- Paper 3 measures how the distance between molecules relates to the difference in their labels in S01.

These three experiments passed their separate hERG Ki checks. The rest of each paper stays closed. This block preserves searches, leaves MoleculeACE alone and submits no jobs. The last command previews the capped and uncapped searches.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  set -o pipefail
  REV=4792ace77c442b964fae3fe369019c4d58a51569
  P=/data/stat-ecr/scat9264/papers
  R="$P/run_2026_12_18_72fe9ec7"
  L=tests/experiments/papers/ledger.py
  test "$(git branch --show-current)" = similarity-metrics-study &&
    git diff --quiet HEAD -- || { git --no-pager status --short --branch -uno ; exit 1 ; }
  git fetch -q origin similarity-metrics-study &&
    git merge-base --is-ancestor HEAD "$REV" &&
    git merge --ff-only -q "$REV" &&
    test "$(git rev-parse HEAD)" = "$REV" && git diff --quiet HEAD -- ||
    { echo "Check the production revision" ; git rev-parse HEAD ; exit 1 ; }
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh || exit 1
  export PYTHONPATH="$PWD/src:$PWD/tests"
  python3 -Bu "$L" --run "$R" paper2-start --only c01 c04 --apply &&
  python3 -Bu "$L" --run "$R" paper3-start --only s01 --apply || exit 1
  report=$(mktemp "$R/logs/first_experiments_XXXXXXXX") || exit 1
  echo "Full report $report"
  python3 -Bu tests/slurm_scripts/papers_tonight.py --run "$R" --worker-repo "$PWD" \
    --check "$P/check_pruned_herg_ki_14327266" --fast-uncapped --scores --track |
    tee "$report" | awk '
      /^Failed \| / {task=$3; step=$5; next}
      /^  Saved error \| / {
        if (step != "search_pruned" || task !~ /^(ginkgo_acsins|ginkgo_hic|abcov_kd)$/)
          print task, step, $0
        next
      }
      /^Check [^ ]+ [^ ]+ \| .* \| TIMEOUT \| / {timeouts++; next}
      /^(Code |Check \||Check active|Active jobs|Main searches recorded|Verified |Invalid |Incompatible |Now |First experiments after|Rebuild \||Production |With both searches|PRODUCTION_PREVIEW=|hERG Ki \||  Final comparison|The four hERG|Work changed|Private check|MoleculeACE \||MOLECULEACE_CHECK=|Check the (private|saved)|  Uncovered|Estimate after updating|Cannot |Progress \||  [^ ]+ \| (capped|uncapped) fold|Paused \|)/
      END {if (timeouts) print "Earlier jobs at their time limit |", timeouts}
    '
)
```

**Send the short output here.** The short report includes new failures such as CDR H3 and identifies any proposed searches on folds that failed. The full report keeps every error, including Ginkgo and AbCoV KD. `Now` is the current queue. `With both searches` estimates what the queue would need after adding augmentation. The preview ID changes when the experiments open.

## Check only the failed antibody fits

If the corrected check has already run, send its output. Otherwise use the block below on an allocated CPU after any MoleculeACE retry finishes. The earlier code looked for the importance scores using the wrong training samples.

**If the prompt says `arc-login`**, run this line on its own and wait for the prompt to change to `arc-c…`. Skip this line if you already have an interactive ARC CPU session with 8 CPUs and 64 GB.

```bash
srun --clusters=arc -p interactive --time=00:59:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

**Inside the ARC session**, paste this block. It uses a separate copy of the code. It writes check files and logs, leaves the live ledger and queued jobs alone, and submits no batch jobs.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch origin similarity-metrics-study && (
  P=/data/stat-ecr/scat9264/papers
  REV=c96e3e592ec2581aac5803cce398572d9d8b8db6
  D="$P/preview_$REV"
  if ! test -d "$D"; then git worktree add --detach "$D" "$REV" || exit 1; fi
  cd "$D" && test "$(git rev-parse HEAD)" = "$REV" && git diff --quiet HEAD || exit 1
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/slurm_scripts/papers_early_checks.py \
    --run "$P/run_2026_12_18_72fe9ec7" --only failed-searches --use-remaining
)
```

**Send the terminal output here**, including any log locations. If the session ends early, send the last lines you have.

The check uses the saved training samples from Ginkgo AC-SINS, Ginkgo HIC and AbCoV KD. A finite Spearman correlation for one fit cannot verify an entire search. Leave the failed attempts in place until the log shows which failures the correction explains.

[Master list and handoff](PAPERS_TONIGHT.md#where-to-resume)
