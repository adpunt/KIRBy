# Start the checked experiments on ARC

For the [H3 preview](#recover-the-four-h3-results) alone, skip ahead. That preview leaves all experiments as they are.

**To open just C01, C04 and S01, use this first block on the ARC login node.** Leave any separate check running. The block updates the code that waiting jobs will use. It opens three experiments for the prediction tasks that have their inputs.

- Paper 2 compares single views in C01 and checks the effect of feature importance on distances in C04.
- Paper 3 measures how the distance between molecules relates to the difference in their labels in S01.

These three experiments passed their separate hERG Ki checks. The rest of each paper stays closed. This block preserves searches, leaves MoleculeACE alone and submits no jobs. The last command previews the capped and uncapped searches.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=401779559552cb98e133c413e603d5f70ac79558
  P=/data/stat-ecr/scat9264/papers
  test "$(git branch --show-current)" = similarity-metrics-study && git diff --quiet HEAD -- &&
    git fetch -q origin similarity-metrics-study && git merge --ff-only -q "$V" &&
    git diff --quiet "$V" -- . ':(exclude)*.md' ||
    { echo "Check the production checkout"; git --no-pager status --short --branch -uno; git rev-parse HEAD; exit 1; }
  bash tests/slurm_scripts/papers_first_experiments.sh "$P/run_2026_12_18_72fe9ec7" "$P/check_pruned_herg_ki_14327266" --apply
)
```

**Send the short output here.** `Now` shows current coverage. `With both searches` estimates what the queue would need after adding augmentation. The preview ID changes when the experiments open.

If the connection drops, repeat the same block. It keeps completed work and creates a separate log under `logs/first_experiments_*` on each call. The [command](tests/slurm_scripts/papers_first_experiments.sh) prints new errors such as CDR H3 and keeps all the Ginkgo and AbCoV KD details in the log. It stops if there are local edits to tracked files or the code differs from the checked revision.

## Recover the four H3 results

**Preview on the ARC login node.** This block works independently of opening any experiments. It creates a separate copy of the reviewed code if needed. It reads the original scores without fitting a model, updating the production checkout or changing the ledger.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch -q origin similarity-metrics-study && (
  P=/data/stat-ecr/scat9264/papers
  V=401779559552cb98e133c413e603d5f70ac79558
  D="$P/preview_$V"
  if ! test -d "$D"; then git worktree add --detach "$D" "$V" || exit 1; fi
  cd "$D" && test "$(git rev-parse HEAD)" = "$V" && git diff --quiet HEAD -- || exit 1
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/experiments/papers/recover_search_summary.py \
    --run "$P/run_2026_12_18_72fe9ec7" --dataset cdr_flexibility_h3
)
```

Compare the displayed folds and inner AUROC scores with the [verified results](PAPERS_TONIGHT.md#arc-progress). The four affected folds were 0, 1, 3 and 4. Fold 2 already passed. If a job has taken the task or an attempt has changed, check the latest report before doing anything else. The preview ID belongs only to the exact files and attempts checked.

After reviewing the matching results, repeating the last Python command with the printed `--apply` argument verifies the evidence again. It corrects only those failed records, keeps the previous errors, times and attempts, and submits no jobs. Confirm the corrected folds using the next verified ledger report. An earlier preview cannot authorise changes on a later attempt.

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
