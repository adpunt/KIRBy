# The next ARC check for the December run

Use this once for `run_2026_12_18_72fe9ec7`. If you already ran the check at `7359cb53`, send the output you have. A second run can repeat work.

**If the prompt says `arc-login`**, run this line on its own and wait for the prompt to change to `arc-c…`. Skip this line if you already have an interactive ARC CPU session with 8 CPUs and 64 GB.

```bash
srun --clusters=arc -p interactive --time=00:59:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

**Inside the ARC session**, paste this block. It uses a separate copy of the code. It writes check files and logs, leaves the live ledger and queued jobs alone, and submits no batch jobs.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch origin similarity-metrics-study && (
  P=/data/stat-ecr/scat9264/papers
  REV=7359cb5328b3a8ae93b691d7ff70d6ab22550243
  D="$P/preview_$REV"
  if ! test -d "$D"; then git worktree add --detach "$D" "$REV" || exit 1; fi
  cd "$D" && test "$(git rev-parse HEAD)" = "$REV" && git diff --quiet HEAD || exit 1
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/slurm_scripts/papers_early_checks.py \
    --run "$P/run_2026_12_18_72fe9ec7" --check "$P/check_pruned_herg_ki_14327266" \
    --moleculeace-dir /data/stat-ecr/scat9264/moleculeace_benchmark \
    --only failed-searches s01 c04 c01 moleculeace augmentation --use-remaining
)
```

**Send the terminal output here**, including any log locations. If the session ends early, send the last lines you have.

The first check repeats the fits behind the 15 failed antibody searches on the saved training samples. The checks for the first Paper 2 and 3 experiments can continue even if those fits fail. The hERG Ki comparison uses the time left to check capped and uncapped augmentation with the DNN and SVM. A timeout leaves that check unfinished.

[Master list and handoff](PAPERS_TONIGHT.md#where-to-resume)
