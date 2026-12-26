# Install the ledger corrections on ARC

**Run only this first block on the ARC login node.** The earlier installation stopped because ARC has six edited pretraining files and 122 deleted Slurm logs. Leave those changes in place. The update at `1e8bd145` preserves those files and reports which scores a restarted job reused.

**If you already saw `Installed | c37b1ad0`**, send that report first. It includes the H3 check. Skip this installation for now.

The installer saves the edited files under `logs/install_check_…/preserved` in this run. It checks the original folds on a separate copy with your edits included. It stops if a file would be overwritten, another edit arrives during the checks or the report fails. A successful installation keeps all six edits, leaves the logs deleted and records the installed revision in `installed.json`. Results, settings, attempts and jobs stay in place.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=1e8bd14559717c4e88b7d63679e9d6ff23ed1131
  R=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
  set -o pipefail
  git fetch -q origin similarity-metrics-study &&
  git show "$V:tests/slurm_scripts/papers_install.sh" | bash -s -- --install "$V" "$R"
)
```

**Read the last line beginning with `Installed` or `Stopped`.** If installation stopped, keep any local edits and send the message and full report path to the ledger chat. If installation succeeded, confirm the installed revision, the count of verified original folds and the proposed H3 correction. A running worker can still use earlier code. Waiting jobs will read the checkout when they start.

**After installation** · Review the four saved H3 results first. The [antibody chat](codex://threads/01a2aeb4-072b-7a23-9ebd-61a6b1a664a8) is handling the separate [antibody check](#check-only-the-failed-antibody-fits). Check there before repeating it. The [C04 preview](#preview-c04-alone) is separate from opening any experiments. Save the full report and refresh coverage after changes.

## Recover the four H3 results

The install report includes a preview when these summary errors are present. Use the following block on the login node only if you need a fresh preview. It reads the saved results with the installed code. Leave the ledger unchanged until the scores match the verified results.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=1e8bd14559717c4e88b7d63679e9d6ff23ed1131
  if [ "$(git rev-parse HEAD)" = c37b1ad0ce3c08b3c8cf8593bc8704f58eb6ecb8 ]; then
    V=c37b1ad0ce3c08b3c8cf8593bc8704f58eb6ecb8
  fi
  P=/data/stat-ecr/scat9264/papers
  set -o pipefail
  git show "$V:tests/slurm_scripts/papers_install.py" |
    python3 -I -B - --verify "$V" "$P/run_2026_12_18_72fe9ec7" || exit 1
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/experiments/papers/recover_search_summary.py \
    --run "$P/run_2026_12_18_72fe9ec7" --dataset cdr_flexibility_h3
)
```

Compare the displayed folds and inner AUROC scores with the [verified results](PAPERS_TONIGHT.md#arc-progress). The four affected folds were 0, 1, 3 and 4. Fold 2 already passed. If a job has taken the task or an attempt has changed, check the latest report before doing anything else. The preview ID belongs only to the exact files and attempts checked.

After reviewing the matching results, repeat the **whole block** with the printed `--apply` argument appended to the line ending in `--dataset cdr_flexibility_h3`. This verifies the evidence again. It corrects only those failed records, keeps the previous errors, times and attempts, and submits no jobs. Confirm the corrected folds using the next verified ledger report. An earlier preview cannot authorise changes on a later attempt.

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
  REV=1e8bd14559717c4e88b7d63679e9d6ff23ed1131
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

## Preview C04 alone

**After installation and H3 review** · This optional login check shows how many regression tasks have the views needed to test whether feature importance improves predictions from nearby samples. C04 does not use a hybrid winner or the final DNN. Checking it separately leaves the other experiments alone.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=1e8bd14559717c4e88b7d63679e9d6ff23ed1131
  if [ "$(git rev-parse HEAD)" = c37b1ad0ce3c08b3c8cf8593bc8704f58eb6ecb8 ]; then
    V=c37b1ad0ce3c08b3c8cf8593bc8704f58eb6ecb8
  fi
  R=/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7
  set -o pipefail
  git show "$V:tests/slurm_scripts/papers_install.py" |
    python3 -I -B - --verify "$V" "$R" || exit 1
  export KIRBY_SKIP_INSTALLS=1
  source ./setup.sh &&
  PYTHONPATH="$PWD/src:$PWD/tests" python3 -Bu tests/experiments/papers/ledger.py \
    --run "$R" paper2-start --only c04
)
```

Check that the selection lists only `c04`. The last number on the C04 line counts calculations eligible before memory and time checks. This preview does not submit a job or open an experiment. Once the scope and order are approved, repeating the **whole block** with `--apply` after `--only c04` opens this comparison for the available tasks. Existing general jobs can take it. Check the queue again before adding jobs.

## Open the three checked experiments

**C01 needs a decision before this combined command.** Review [which samples the prediction network uses to decide when to stop training](PAPERS_LEDGER_QUESTIONS.md#which-samples-stop-the-prediction-network-from-training). C04 and S01 do not need the C01 predictions. Installation leaves all three experiments closed if they were closed before.

**Order of work still needs checking.** The code below permits S01 before Full. The instruction to finish the initial searches before Paper 3 would make S01 wait. Use the separate opening command only after confirming the timing of these three experiments. This does not affect the installation.

**This changes the live settings.** Keep this separate from installation. First check which earlier workers are active. Only open the three experiments when the production version and scope are confirmed. The hERG Ki checks on ARC verified C01 and C04 for Paper 2 and S01 for Paper 3. They depend on the required views. The separate MoleculeACE check has its own requirements.

- C01 evaluates each single view.
- C04 checks the effect of feature importance on distances.
- S01 measures how distance relates to a difference in labels.

```bash
cd /data/stat-ecr/scat9264/KIRBy && (
  V=1e8bd14559717c4e88b7d63679e9d6ff23ed1131
  if [ "$(git rev-parse HEAD)" = c37b1ad0ce3c08b3c8cf8593bc8704f58eb6ecb8 ]; then
    V=c37b1ad0ce3c08b3c8cf8593bc8704f58eb6ecb8
  fi
  P=/data/stat-ecr/scat9264/papers
  set -o pipefail
  git show "$V:tests/slurm_scripts/papers_install.py" |
    python3 -I -B - --verify "$V" "$P/run_2026_12_18_72fe9ec7" || exit 1
  bash tests/slurm_scripts/papers_first_experiments.sh "$P/run_2026_12_18_72fe9ec7" "$P/check_pruned_herg_ki_14327266" --apply
)
```

The [command](tests/slurm_scripts/papers_first_experiments.sh) opens C01, C04 and S01. It leaves other experiment choices as they were, submits no jobs and only previews capped and uncapped searches. Read the full report if it stops partway through. Check which experiments actually opened. Review the new coverage before submitting any more jobs. The earlier estimate of 148 waiting jobs covers only the work ready at the time.

[Master list and handoff](PAPERS_TONIGHT.md#where-to-resume)
