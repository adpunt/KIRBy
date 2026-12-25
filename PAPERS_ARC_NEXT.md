# Install the ledger corrections on ARC

**Run only this first block on the ARC login node.** If you already tried the earlier installation for `b59491df`, read its `Installed` or `Stopped` report first. The installer checks the saved original folds on a separate copy. If the checks pass, the production checkout moves forward to the reviewed revision. The installer leaves results, settings, attempts and jobs in place. It writes a report under the run’s `logs` directory.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=b1e0d0b2bbef92ee6c54bfdbe1d4980700d66d19
  R=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
  set -o pipefail
  git fetch -q origin similarity-metrics-study &&
  git show "$V:tests/slurm_scripts/papers_install.sh" | bash -s -- --install "$V" "$R"
)
```

**Read the last line beginning with `Installed` or `Stopped`.** If installation stopped, keep any local edits and send the message and full report path to the ledger chat. If installation succeeded, confirm the installed revision, the count of verified original folds and the proposed H3 correction. A running worker can still use earlier code. Waiting jobs will read the checkout when they start.

**After installation** · Review the four saved H3 results first. Use the [antibody check](#check-only-the-failed-antibody-fits) inside an allocation. Opening experiments is a [separate action](#open-the-three-checked-experiments). Save the full report and refresh coverage after changes.

## Recover the four H3 results

The install report includes a preview when these summary errors are present. Use the following block on the login node only if you need a fresh preview. It reads the saved results with the installed code. Leave the ledger unchanged until the scores match the verified results.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=b1e0d0b2bbef92ee6c54bfdbe1d4980700d66d19
  P=/data/stat-ecr/scat9264/papers
  git diff --quiet "$V" -- . ':(exclude)*.md' || exit 1
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/experiments/papers/recover_search_summary.py \
    --run "$P/run_2026_12_18_72fe9ec7" --dataset cdr_flexibility_h3
)
```

Compare the displayed folds and inner AUROC scores with the [verified results](PAPERS_TONIGHT.md#arc-progress). The four affected folds were 0, 1, 3 and 4. Fold 2 already passed. If a job has taken the task or an attempt has changed, check the latest report before doing anything else. The preview ID belongs only to the exact files and attempts checked.

After reviewing the matching results, repeating the last Python command with the printed `--apply` argument verifies the evidence again. It corrects only those failed records, keeps the previous errors, times and attempts, and submits no jobs. Confirm the corrected folds using the next verified ledger report. An earlier preview cannot authorise changes on a later attempt.

## Check only the failed antibody fits

If the corrected check has already run, review its log before repeating it. Otherwise use the block below on an allocated CPU when the session is free. The earlier code looked for the importance scores using the wrong training samples.

**If the prompt says `arc-login`**, run this line on its own and wait for the prompt to change to `arc-c…`. Skip this line if you already have an interactive ARC CPU session with 8 CPUs and 64 GB.

```bash
srun --clusters=arc -p interactive --time=00:59:00 --cpus-per-task=8 --mem=64G --pty /bin/bash
```

**Inside the ARC session**, paste this block. It uses a separate copy of the code. It writes check files and logs, leaves the live ledger and queued jobs alone, and submits no batch jobs.

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch origin similarity-metrics-study && (
  P=/data/stat-ecr/scat9264/papers
  REV=b1e0d0b2bbef92ee6c54bfdbe1d4980700d66d19
  D="$P/preview_$REV"
  if ! test -d "$D"; then git worktree add --detach "$D" "$REV" || exit 1; fi
  cd "$D" && test "$(git rev-parse HEAD)" = "$REV" && git diff --quiet HEAD || exit 1
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/slurm_scripts/papers_early_checks.py \
    --run "$P/run_2026_12_18_72fe9ec7" --only failed-searches --use-remaining
)
```

**Send the terminal output to the antibody chat**, including any log locations. If the session ends early, send the last lines you have.

The check uses the saved training samples from Ginkgo AC-SINS, Ginkgo HIC and AbCoV KD. A finite Spearman correlation for one fit cannot verify an entire search. Leave the failed attempts in place until the log shows which failures the correction explains and the earlier saved scores have been checked. [Proof required for a retry](PAPERS_LEDGER_REVIEW/antibodies.md).

## Open the three checked experiments

**C01 needs a decision before this combined command.** Review [which samples the prediction network uses to decide when to stop training](PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training). C04 and S01 do not need the C01 predictions. Installation leaves all three experiments closed if they were closed before.

**Order of work still needs checking.** The code below permits S01 before Full. The instruction to finish the initial searches before Paper 3 would make S01 wait. Use the separate opening command only after confirming the timing of these three experiments. This does not affect the installation.

**This changes the live settings.** Keep this separate from installation. First check which earlier workers are active. Only open the three experiments when the production version and scope are confirmed. The hERG Ki checks on ARC verified C01 and C04 for Paper 2 and S01 for Paper 3. They depend on the required views. The separate MoleculeACE check has its own requirements.

- C01 evaluates each single view.
- C04 checks the effect of feature importance on distances.
- S01 measures how distance relates to a difference in labels.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=b1e0d0b2bbef92ee6c54bfdbe1d4980700d66d19
  P=/data/stat-ecr/scat9264/papers
  test "$(git branch --show-current)" = similarity-metrics-study &&
    git diff --quiet HEAD -- && git diff --cached --quiet HEAD -- &&
    git diff --quiet "$V" -- . ':(exclude)*.md' || exit 1
  bash tests/slurm_scripts/papers_first_experiments.sh "$P/run_2026_12_18_72fe9ec7" "$P/check_pruned_herg_ki_14327266" --apply
)
```

The [command](tests/slurm_scripts/papers_first_experiments.sh) opens C01, C04 and S01. It leaves other experiment choices as they were, submits no jobs and only previews capped and uncapped searches. Read the full report if it stops partway through. Check which experiments actually opened. Review the new coverage before submitting any more jobs. The earlier estimate of 148 waiting jobs covers only the work ready at the time.

[Master list and handoff](PAPERS_TONIGHT.md#where-to-resume)
