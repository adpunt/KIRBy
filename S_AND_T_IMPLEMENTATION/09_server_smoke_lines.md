# The server smoke run: the lines she runs

Brief section 11. Written 2026-12-16. Nothing here has been run: no ssh, no scp, no submission.
Every number below carries the file it came from. A number with no file says "not verified".

The run root is `tests/results/st_smoke_2026-12-16`, made with `--no-pointer` so it does not
become the live run (`orchestrate/ledger.py:1104-1107`). Every line below names its rows, so no
job claims a row that is waiting on one of her four open settings.

Paths used throughout:

| what | value | from |
|---|---|---|
| repository | `/data/stat-ecr/scat9264/KIRBy` | `runbook/README.md` "Before any stage" |
| venv | `/data/stat-cadd/scat9264/py311-kirby` | `setup.sh:43` |
| panels and benchmark folders | `GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data` | `F41_SERVER_RUN.md:182-184`; read by `per_time_step.py:128` and `per_series.py:211` |
| BEANS folder | `KIRBY_BEANS_DIR=$GRID_DATA_ROOT/benchmarks_protocol/beans_bats` | `per_series_beans_bats.py:106-113` (this is the only loader that does **not** fall back to `GRID_DATA_ROOT`) |
| temporary files | `TMPDIR=/data/stat-ecr/scat9264/tmp_grid` | `F41_SERVER_RUN.md:186-187` |

One thing is deliberately **not** set in any line below: `PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs`.
That folder was installed with scipy 1.15.3 and numba 0.61.0 (`F41_SERVER_RUN.md:195`), where the
venv is held at scipy 1.11.4 and numba 0.59.0 (`requirements-working.txt:270,392`). The f41 scripts
read `grid_pkgs`; a ledger job must not, or a vector dataset in the same run root is scored under a
different scipy. aeon, tsai and tsfresh go into the venv instead, by the install command below.

---

## 1. The install command, once, in the venv, before any smoke line

`worker.sh:20` sets `KIRBY_SKIP_INSTALLS=1`, and skip mode installs nothing (`setup.sh:129-180`):
it only prints a warning naming whichever of aeon, tsai, tsfresh and captum 0.8.0 is missing. So the
packages go in once, by hand, on the login node. These are `setup.sh`'s own three blocks
(`:258`, `:265-271`, `:277-284`), with `--no-deps` on tsai and tsfresh for the reasons written there
(tsai 0.4.0 would upgrade imbalanced-learn, which the federated undersampling reads; tsfresh 0.21.2
asks for scipy >= 1.14.0 against the pinned 1.11.4):

```
cd /data/stat-ecr/scat9264/KIRBy && /data/stat-cadd/scat9264/py311-kirby/bin/pip install -c constraints.txt 'aeon==1.3.0' 'captum>=0.8.0' 'fastai>=2.7.18' 'pyts>=0.13.0' 'stumpy>=1.11.1' 'statsmodels>=0.13' 'patsy>=0.4.1' pywavelets cloudpickle 'tqdm>=4.10.0' 'requests>=2.9.1' 'torchaudio==2.2.2' && /data/stat-cadd/scat9264/py311-kirby/bin/pip install -c constraints.txt --no-deps 'tsai==0.4.0' 'tsfresh==0.21.2'
```

`torchaudio` is in that line because `per_series_beans_bats.py:250` imports it for the MFCC step and
it appears in neither `requirements-working.txt` nor `setup.sh` (grep, this session). torch is pinned
to 2.2.2 (`requirements-working.txt:453`); that torchaudio 2.2.2 is its matching release is **not
verified** in the repository.

Check it took, on the login node:

```
cd /data/stat-ecr/scat9264/KIRBy && export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
```

A clean source prints no `WARNING (skip mode): ... missing` line (`setup.sh:175-177`).

---

## 2. The BEANS bats fetch, once, before BEANS appears in any smoke line

`/Volumes/seagate/benchmarks_protocol/beans_bats/` holds only `calls.csv` and `prat_meta/` — no
audio, no zip, no view file (measured 2026-12-16, `map_check.md` finding 9 item 14). The download is
5,246,087,171 bytes = 5.25 GB and unzips to 18.8 GB of WAV
(`map_datasets_per_series.md:505`; the same two numbers are in `per_series_beans_bats.py`'s
`fetch_audio` docstring). Then the (10 000, 500, 20) float32 view is built one call at a time,
400 MB on disk (`per_series_beans_bats.py:300-306`).

**Until this has finished, `beans_bats` and `beans_bats_tabular` cannot be in the run.** Both steps
resume, so a cut-off job is restarted with the same command.

Runs: the download, the unzip and the MFCC view for 10,000 calls. Seconds per call are NOT CHECKED
(`map_datasets_per_series.md:510-511`), so 8 hours is a budget, not an estimate.

```
srun --clusters=htc -p short --cpus-per-task=4 --mem=32G --time=08:00:00 --pty /bin/bash
```

```
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export KIRBY_BEANS_DIR=$GRID_DATA_ROOT/benchmarks_protocol/beans_bats
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
python -u src/kirby/datasets/per_series_beans_bats.py fetch
python -u src/kirby/datasets/per_series_beans_bats.py grid
```

The file is given by path, not as `-m kirby.datasets...`, because `setup.sh:101` unsets `PYTHONPATH`
inside the venv. That file imports nothing of KIRBy's at module level, so running it by path works
with no path setup (checked this session on this machine: `--help` prints its three steps). The same
`setup.sh:101` is the second reason no line here sets `PYTHONPATH` to `grid_pkgs`: a value exported
before sourcing would be thrown away anyway.

Whether an htc compute node can reach
`https://storage.googleapis.com/ml-bioacoustics-datasets/egyptian_fruit_bats.zip` is **not
verified**. If the download stalls there, run the `fetch` line on the login node and keep only the
`grid` line inside the srun shell.

---

## 3. The ledger run root, on the login node

54 rows: the 29 dataset entries of brief section 9, each under its own name and its `_tabular`
name, less UCR Crop and RoBo6, which brief section 11 holds back until she gives their groups.
`--no-opig --no-cross` keeps the OPIG and cross rows out of a smoke root.

```
cd /data/stat-ecr/scat9264/KIRBy
git pull --ff-only origin similarity-metrics-study
python tests/experiments/orchestrate/ledger.py --run tests/results/st_smoke_2026-12-16 init --no-pointer --no-opig --no-cross --datasets lsst lsst_tabular beans_bats beans_bats_tabular speck5 speck5_tabular speck6 speck6_tabular speck7 speck7_tabular fi2010_k10 fi2010_k10_tabular fi2010_k20 fi2010_k20_tabular fi2010_k30 fi2010_k30_tabular fi2010_k50 fi2010_k50_tabular fi2010_k100 fi2010_k100_tabular lobench lobench_tabular qlib_csi300_alpha158 qlib_csi300_alpha158_tabular master_last_day_h5 master_last_day_h5_tabular master_last_day_h2 master_last_day_h2_tabular master_last_day_h7 master_last_day_h7_tabular master_last_day_h10 master_last_day_h10_tabular corporate_bonds corporate_bonds_tabular option_panel_ret option_panel_ret_tabular option_panel_ret_daily option_panel_ret_daily_tabular option_panel_ret_long_60_daily option_panel_ret_long_60_daily_tabular option_panel_ret_long_60m_daily option_panel_ret_long_60m_daily_tabular option_panel_ret_short_60_daily option_panel_ret_short_60_daily_tabular option_panel_ret_short_60m_daily option_panel_ret_short_60m_daily_tabular option_panel_ret_long_60 option_panel_ret_long_60_tabular option_panel_ret_long_60m option_panel_ret_long_60m_tabular option_panel_ret_short_60 option_panel_ret_short_60_tabular option_panel_ret_short_60m option_panel_ret_short_60m_tabular
```

It prints `rows 54` and `pointer: ... left alone (--no-pointer)`. Run this session on this machine
against a throwaway root (`/Volumes/seagate/claude_tmp/st_impl/ledger_try`) with five of the names:
it printed `rows 5` and left `tests/results/CURRENT_RUN` alone. Each row's first stage holds
`search_f0` to `search_f4` and nothing else (`ledger.py show lsst`, same check), so outer fold 0
only means `--experiment search_f0`.

Before each srun below, the memory rule:

```
bash tests/slurm_scripts/where_to_submit.sh --fits 8 64G
bash tests/slurm_scripts/where_to_submit.sh --fits 20 128G
```

htc gives 11 GB per core on `short` and 10 on `medium` and `long`
(`run_f26_redundancy_penalty.sh:80`), and its nodes are 16- and 20-core
(`submit_dataset.sh:34`, ARC docs `job-scheduling.html`). So 64G needs 8 cores and 128G needs 12 on
`short`. `short`'s wall is 11:59:00 in every batch line the runbook writes
(`runbook/stage2_trials.sh:92`); `medium` is 47:59:00 (`submit_dataset.sh:34`, 48 h maximum).
Whether `short` on htc offers a GPU is **not verified** — `--gres=gpu:1` is on the lines whose
search fits a network, because `select_device` (`src/kirby/models/ts_common.py:174-177`) takes cuda
when torch sees it and the importance methods of brief section 7 are measured on two networks per
kind. If a line sits pending, drop `--gres=gpu:1` and it runs on the CPU, as every vector model
already does (`runbook/README.md`, GPU section).

Every line below is `F41_SERVER_RUN.md:177`'s form —
`srun --clusters=htc --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 --pty /bin/bash` —
with two changes and no others: `-p short` is added, because that line names no partition and so
lands on the default partition, whose wall limit is not in the repository; and `--time` is the one
the job needs. No `--account` appears on any line
(`tests/slurm_scripts/where_to_submit.sh:274`: "no --account: SLURM resolves the default
association"; `runbook/README.md:372`: "There is no account in the header"). No sbatch, no array, no placeholder.
If `srun` on the arc login node refuses `--clusters=htc`, log in to `htc-login.arc.ox.ac.uk` and
pass `--clusters ""` (`runbook/stage2_trials.sh:38-39`).

Each srun shell starts with the same six lines, written once here and referred to below as **the
preamble**:

```
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export KIRBY_BEANS_DIR=$GRID_DATA_ROOT/benchmarks_protocol/beans_bats
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
export NUMBA_DISABLE_CUDA=1 && export KIRBY_RUN=/data/stat-ecr/scat9264/KIRBy/tests/results/st_smoke_2026-12-16
```

`setup.sh:29` already exports `NUMBA_DISABLE_CUDA=1` before anything imports tsfresh; the line above
repeats it so a shell that skipped `setup.sh` still has it. `setup.sh:22` sets `NUMBA_NUM_THREADS=1`
and `OMP_NUM_THREADS` to the allocated cores, which it counts for itself; the three f41 scripts count
cores with `len(os.sched_getaffinity(0))` (`f41_per_series_model_scores.py:144`) and
`tests/experiments/st_smoke.py:186-192` does the same.

---

## 4. The srun lines

**The size check needs no number on any of these lines.** A row carrying the transformation flag
gets `max_feature_matrix_gb` from the job it is running in: `dataset_policy.job_memory_gb` reads
Slurm's `SLURM_MEM_PER_NODE`, and `size_limit_for_job_memory` returns that same number of
gigabytes, because f41's check counts float64 while the stored view is float32, so a view measured
at the job's memory occupies half of it. Outside a job, set `KIRBY_JOB_MEMORY_GB`; with neither,
the run refuses rather than computing with no limit. Which transformations each dataset gets at a
given job memory:

```
python tests/experiments/st_transformation_sizes.py --job-memory-gb 128
```

At 128 GB (probed 2026-12-16): `lsst` gets all eight transformations;
`corporate_bonds`, `lobench` and the ten option panel entries get all but signatures; the five
FI-2010 entries, Qlib, the four MASTER entries and the three Speck entries get neither tsfresh row
nor signatures. The full table is in `PAPER_2_DATASET_SOURCES.md`.

### Line 1 — LSST, both modes (per-series, and per-series transformed into vectors)

Runs two rows, outer fold 0 each. LSST is 4,925 light curves of 36 time steps x 6 passbands
(`dataset_policy.py` lsst entry), so the raw view is 4.3 MB and the largest transformed view is the
signature view at 42,000 features, 0.8 GB (`map_f41_code.md:270` table). 64G is ample. How long the
per-fold searches take is **not measured**; 4 hours is a budget.

```
srun --clusters=htc -p short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 --pty /bin/bash
```

```
<the preamble>
for row in lsst lsst_tabular; do bash tests/slurm_scripts/worker.sh --dataset $row --experiment search_f0 --one-stage; done
```

### Line 2 — the corporate bond panel, per-time-step, flag off

One row, outer fold 0. The windows are 0.38 GiB as float32 and 0.31 GiB for an 80% training block
(`map_check.md` finding 1 table), so 64G holds the view, the `_hash_array` copy
(`find_best_hybrid.py:517-523`) and the two `X_full[idx].copy()` calls (`:6814-6815`, `:6984-6985`)
together. 218 months means the walk-forward splitter has periods to spare. Not measured; 4 hours is
a budget.

```
srun --clusters=htc -p short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 --pty /bin/bash
```

```
<the preamble>
bash tests/slurm_scripts/worker.sh --dataset corporate_bonds --experiment search_f0 --one-stage
```

### Line 3 — the corporate bond panel, per-time-step transformed into vectors

One row, outer fold 0, and the longest line here. Its tsfresh view is 63,423 features = 25 GB, and
extraction is 170 core-hours (`map_f41_code.md:270` table, which also records "bonds at 25 GB would
pass a 32 GB limit and take about 21 h on 8 cores"). The computation needs about twice the result,
parts then `np.concatenate` (same file, the paragraph under that table), so 128G is the class.
170 core-hours over 20 cores is about 8.5 hours, which is over her 8-hour rule, and a search unit
cannot be divided below one row and one fold (`orchestrate/runner.py:56-58`), so it gets one job of
11:59:00 rather than two. If it is cut off, the same command continues it.

```
srun --clusters=htc -p short --cpus-per-task=20 --mem=128G --time=11:59:00 --pty /bin/bash
```

```
<the preamble>
bash tests/slurm_scripts/worker.sh --dataset corporate_bonds_tabular --experiment search_f0 --one-stage
```

### Lines 4, 5 and 6 — Speck at 5, 7 and 6 rounds, per-series, flag off

One row each, outer fold 0, so three separate srun shells — paste one, let it finish, paste the
next. One job per round count because the outer split alone is about 4,700 s (1.3 h) extrapolated
from a measurement on this machine: Speck has one group per sample, 11,000,000 samples, and
`StratifiedGroupKFold` runs at about 0.43 ms per sample (`map_check.md` finding 6). The raw view is
11,000,000 samples x 16 bit positions x 4 ciphertext words as float32 = 2.62 GiB (arithmetic on the
`speck5` registry entry in `dataset_policy.py`), and the pairs are generated by the script, so there
is no Speck file to copy (`F41_SERVER_RUN.md:171`). 64G holds the view and its hash copy. The search
itself is **not measured** on 11,000,000 samples; 8 hours is her limit for one job, and if a round
count does not finish, the restart finds the outer split already cached.

```
srun --clusters=htc -p short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=08:00:00 --pty /bin/bash
```

```
<the preamble>
bash tests/slurm_scripts/worker.sh --dataset speck5 --experiment search_f0 --one-stage
```

The same two blocks again with `speck7`, and again with `speck6`.

### Line 7 — BEANS bats, both modes, only after section 2 has finished

Two rows, outer fold 0 each. The view is (10 000, 500, 20) float32 = 0.37 GiB
(`per_series_beans_bats.py:300-306`). The transformed views at 500 time steps and 20 coefficients
are **not measured** — the view table in `map_f41_code.md:270` has no BEANS row — so 128G is a
margin, not a measurement, and the run itself is not measured either.

```
srun --clusters=htc -p short --gres=gpu:1 --cpus-per-task=12 --mem=128G --time=08:00:00 --pty /bin/bash
```

```
<the preamble>
for row in beans_bats beans_bats_tabular; do bash tests/slurm_scripts/worker.sh --dataset $row --experiment search_f0 --one-stage; done
```

### Watching it

From the login node, at any time:

```
cd /data/stat-ecr/scat9264/KIRBy
python tests/experiments/orchestrate/ledger.py --run tests/results/st_smoke_2026-12-16 status
```

And before pasting any line, the same worker call with `--dry-run` prints the unit it would run and
changes nothing (verified this session against the throwaway root):

```
KIRBY_RUN=tests/results/st_smoke_2026-12-16 python tests/experiments/worker.py --dataset lsst --experiment search_f0 --one-stage --dry-run
```

---

## 5. What is left out of those lines, and what each waits on

**Rewritten 2026-12-16, after Adelaide answered four of the settings and three blockers were
cleared.** One row is one dataset entry in one mode. Of the 58 rows, 46 are now unblocked and 12
wait on two things.

What changed since this section was first written:

| was waiting on | now |
|---|---|
| the option panel's gap (20 rows) | **answered: 0 months.** The ten entries carry `label_horizon=0`; commit `028854b6` |
| LOBench's already-scaled prices (2 rows) | **answered: undone and refitted per fold.** `LOBENCH_SOURCE_SCALING_DEFAULT`; commit `078cb438` |
| MASTER's training-label transform (8 rows) | **written from its own code**, `base_model.py:110-112` and `:19-26`; commit `e84cf5f5` |
| UCR Crop's and RoBo6's groups (4 rows) | **built in the loaders.** Crop takes one group per pixel series, RoBo6 the `id` column of its `meta.csv`; commit `e84cf5f5` |
| no htc node large enough for the three `speck*_tabular` and five `fi2010_*_tabular` rows (8 rows) | **no longer a blocker.** The size check takes its limit from the job's own memory (`size_limit_for_job_memory`) and a view above it is recorded as refused with its measured size while the run goes on with the other views, which is what brief section 5 says. Those rows run with the transformations that fit; `tests/experiments/st_transformation_sizes.py --job-memory-gb <n>` says which |
| BEANS bats' audio | **fetched and its view built on this machine**, 2026-12-16. On the server, section 2 above still has to be run once |

Still waiting, 12 rows:

| rows | how many | waits on |
|---|---:|---|
| `fi2010_k10/k20/k30/k50/k100`, and each `_tabular` | 10 | **how many inner folds a training block of fewer than 6 periods gets.** FI-2010 holds 10 trading days, so outer fold 0 trains on 5, and `WalkForwardGroupSplit` refuses 5 folds on 5 periods (checked by calling it: "fi2010 has 5 ordered periods, and 5 walk-forward folds need at least 6 periods"). Nothing picks a smaller count. Their memory is already worked out, so the line is ready the moment she answers: FI-2010's windows are 21.15 GiB as float32 and 16.92 GiB for an 80% training block (`map_check.md` finding 1), halving to about 10.6 GiB for fold 0's five of ten days; `_hash_array` holds the array and its `tobytes()` copy at once, so about 21 GiB for one view on one fold, and the two `X_full[idx].copy()` calls add 13.5 GiB and 3.4 GiB. That is a 128G job at 12 cores, not the 64G every other row takes |
| `qlib_csi300_alpha158`, `qlib_csi300_alpha158_tabular` | 2 | **which of its two training-label transforms Qlib takes.** Both are ported and neither is a default: `cs_zscore_per_day` is `CSZScoreNorm`, Alpha158's own default (`qlib/contrib/data/handler.py:37-40`), run by 6 of its 15 Alpha158 configurations; `cs_rank_norm_per_day` is `CSRankNorm` (`processor.py:352-360`), run by the other 9, which are its networks. `label_rule_for('qlib_csi300_alpha158')` raises until `qlib_label_transform=` is given |

Those two settings are hers and this file proposes no value for either.
