# BEANS bats · registered CPU check

**31 December 2026.** Both tasks remain closed. The earlier ARC tests on job 14433229 used temporary registration. The [current test](beans_arc.py) checks the shared registration on the same 20 training calls and 10 validation calls. No source recording or group occurs on both sides. The test verifies the order, the 30 recordings and the five accompanying files before fitting.

## ARC interactive check

Run once inside a CPU session with at least four CPUs and 16 GiB. Keep the directory from the earlier check at `/data/stat-ecr/scat9264/p2check.YzD3rUD4/inputs/beans_bats`. The command uses a separate copy of [4fbaa0cc](https://github.com/adpunt/KIRBy/commit/4fbaa0cc11f26daad8a3b807b6e718618bbb3538).

```bash
cd /data/stat-ecr/scat9264/KIRBy && git fetch --quiet --no-tags origin similarity-metrics-study && L=$(mktemp /data/stat-ecr/scat9264/papers/next.XXXXXXXX) && git --no-pager show d9bef46bd373:tests/slurm_scripts/papers_december.py > "$L" && python3 -B "$L" beans-check
```

Record the job, directory, seven times and final check in the [interactive report](../PAPER2_DATASETS/interactive.md). Each request has the approved 10,800-second fit limit. The private worker stops a diagnostic after 125 seconds. A repeat verifies completed fits in their original jobs and refuses to restart incomplete attempts. No changes to live settings or jobs.

## Mac check

[All seven fits passed](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx349d.log) with a simulated allocation. Both additions matched the two separately saved inputs in order and value. A second simulated job with different memory read the results again. All 102 files were unchanged.

| Input | Classifier | Width | Correct out of 10 validation calls | Fit seconds |
|---|---|---:|---:|---:|
| MFCC sequence | quantiles_rf_620 | 20 | 0 | 8.29 |
| RMS sequence | quantiles_rf_620 | 1 | 2 | 9.97 |
| Both sequences | quantiles_rf_620 | 21 | 1 | 8.06 |
| MFCC statistics | RF | 80 | 4 | 6.05 |
| Duration and count | RF | 2 | 1 | 5.14 |
| Both vectors | RF | 82 | 3 | 6.26 |
| MFCC converted to TSF | RF | 420 | 3 | 4.39 |

These diagnostic scores cannot select a classifier. Keep the released split and the recording split separate in any later comparison. The whole call and the original window also need separate comparisons.

[The seven settings](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx349c.log) differ from the December archive only in the code revision, fit limit and resulting identifiers for the starting fits. [All 96 files and imports checked](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/gx349h.log) matched Git. Matching the earlier diagnostic inputs does not verify any additional setting or GPU fit.
