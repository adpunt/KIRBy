# Running the three f41 scripts on ARC (htc, GPU)

Framework experiment f41. Uses each dataset's published train/test split once, as the dataset's authors did. Her words, 2026-12-03: "these are standalone scripts meant to mimic the authors", "USE THEIR SPLITS". This is NOT a decision about folds in the KIRBy framework (src/kirby/, find_best_hybrid, run_dataset.py). Never carry "one split, no folds" into src/ or any other experiment.

The three scripts are `f41_per_series_model_scores.py`, `f41_per_time_step_model_scores.py` and
`f41_transform_to_vector_scores.py`. Each one reads its inputs under `GRID_DATA_ROOT` and writes
under `GRID_OUT_ROOT`. With neither set, both are `/Volumes/seagate`, which is the Mac behaviour.
The layout below each root is the same as on the Seagate drive. All three live in
`tests/experiments/framework/`; they import `b11_speck_published.py` and `grid_s_seconds_per_fit.py`
from `tests/experiments/benchmarks/`.

Split: every dataset is scored once on its published train/test split; there is no `--folds`
(giving it is an error). Per-series: LSST `is_train`, Crop_TRAIN / Crop_TEST, RoBo6 `meta.csv`
split, Speck generated with `--speck-n-train` / `--speck-n-test` (no default; candidates in
`f41_per_series_model_scores.py --help`). Per-time-step: each folder's `meta.json` published split
(MASTER: `split.npy`); the option panel refits every month on all earlier months and scores the
next month, 162 test months (her decision, 2026-12-03). `--validation-share` is needed only for the
option panel, the one dataset with no published validation set. Scores are written to
`scores_published_split.jsonl` in each score folder.

## Settings she has decided (2026-12-04, her words quoted)

- `--combine cross` ("How model options are combined - cross").
- Speck: `--speck-n-train 10000000 --speck-n-test 1000000` ("gohr's sizes are good").
- `--tsfresh-selected-features efficient` ("sure do efficient for now, this is a basic test. make note
  that this has to be expanded for actual kirby"). **For KIRBy itself, tsfresh selection must be
  expanded beyond "efficient"; f41's choice is not KIRBy's.**
- `--tree-values table` ("Tree model values - table").
- `--fi2010-features`: both 40 and 144, as two runs ("sure run both").
- `--validation-share 0.2` for the option panel ("yea 0.2 is fine").
- No per-fit time limit: `--job-hours 47` per job, Slurm `--time=48:00:00` ("give every job a 48-hour
  budget instead of a fixed limit per fit. - sure, get rid of per fit time limits", 2026-12-04; this
  replaces her earlier "3,600 s per fit time limit"). Each fit is stopped at the time the job has left
  divided by the fits it has left, so fast fits leave their time to slow ones; the last 30 minutes
  are kept free. Option panel: a fit's share is split over its 162 monthly refits.
- `--feature-scaling`: both `train_zscore` and `train_robust_zscore_clip3`, as separate runs
  ("Feature scaling - yea try both"). **For KIRBy itself this is a decision still to be made:
  whether to scale features at all, and if so which scaling, possibly both. Her words: "make it
  clear in documentation that this should be a decision - whther to use feature scaling and if so,
  which (potentially both)". f41 running both is not that decision.**
- `--window-bonds-options 6 12 36` for corporate bonds and the option panel ("yes" to 6, 12 and 36
  months for both datasets). Sources: 12 months in the monthly-stock sequence papers (Cong et al.
  2021; AlphaPortfolio; Chen et al. 2026); 6 months bond momentum (Jostova et al. 2013); 36 months
  (Bell et al. variable `var`; Heston et al. 2023 option momentum, upper end). No paper runs a
  sequence model on monthly bond or option returns.

- Attention pooling copies FCN's training settings ("Attention pooling - sure copy FCN"): Adam 0.001,
  learning rate halved after 50 epochs without a fall in training loss (minimum 0.0001), 2,000 epochs,
  the epoch with the lowest training loss kept, batch 16 or 64. No source publishes attention
  pooling's own settings.

Her decisions of 2026-12-09:
- The defaults this experiment decides are four: per-series fast, per-series full, per-time-step fast,
  per-time-step full. The vector defaults are already set.
- The transformations to vector input need no defaults of their own: "those don't need defaults they
  will use the vector-based defaults".
- A network that runs out of its time share stays without a score: "Either it does just run too long
  and shouldn't be considered or the scripts are broken up enough that it works".
- Every per-series dataset and every per-time-step dataset is queued: "I need it all / every single one".

Queued on 2026-12-09: per-series LSST and Crop, networks and other models, 10 parts each (40 jobs).

Her cuts of 2026-12-09 ("I just need to get a sense of a handfulof tasks across different datasets to see
what default models/settings work best. this is not publication level results"; "the cross still needs to
happen"):
- Speck 5 and Speck 7 only (Speck 6 not run).
- Per-time-step: one feature scaling, train_zscore.
- FI-2010 at 40 features only; endpoints 10 and 100 events ahead only (tasks 0 and 4).
- Option panel: ret_daily only (task 1), the return in every table and figure script of the authors' code.
- MASTER: last-day view only; label horizon 5 days only.
- Minimum per fit 6 minutes ("6 min per fit"): FI-2010 18 jobs, option panel 6, LOBench 5, Qlib 5,
  MASTER last-day 6, bonds 6 (46 jobs). Per-series RoBo6, Speck 5, Speck 7: 10 network jobs and 3 jobs
  for the other models each (39 jobs).

Job files: `f41_score_job.sh` (per-series, one dataset and model group per job) and
`f41_score_job_time_step.sh` (per-time-step, one dataset, scaling and FI-2010 feature count per job).

Timing: `f41_per_series_model_scores.py --crash-check` and `f41_per_time_step_model_scores.py
--timing-run` measure seconds on the server without touching the score files. Every concurrent job
gets its own `--out-name`.

## 0. Before the server

The three f41 scripts, `f41_server_check.py`, `f41_server_files.txt` and this file are untracked
in git on 2026-12-03. They reach the server only after a commit and push, then `git pull` on the
server.

## 1. Data to copy

One line per file, size in bytes from `ls -l` on the Mac (2026-12-03). The paths are relative to
`/Volumes/seagate` on the Mac and to `GRID_DATA_ROOT` on the server. The same list, without sizes,
is `f41_server_files.txt` next to this file.

| bytes | file |
|---:|---|
| 8,555,463 | benchmarks_protocol/lsst/lsst.npz |
| 5,428,800 | benchmarks_protocol/ucr_crop/raw/Crop/Crop_TRAIN.txt |
| 12,667,200 | benchmarks_protocol/ucr_crop/raw/Crop/Crop_TEST.txt |
| 566,400,128 | benchmarks_protocol/robo6/arrays/mag.npy |
| 566,400,128 | benchmarks_protocol/robo6/arrays/phase.npy |
| 290,605 | benchmarks_protocol/robo6/arrays/meta.csv |
| 5,711 | grid_s_timing/seconds_both_20261202_191602.jsonl (per-series --dry-run hours only) |
| 1,276 | grid_t_data/fi2010/load.py |
| 8,953 | grid_t_data/fi2010/meta.json |
| 423,806,528 | grid_t_data/fi2010/X.npy |
| 14,715,628 | grid_t_data/fi2010/y.npy |
| 1,913,207 | grid_t_data/fi2010/time.npy |
| 1,755 | grid_t_data/lobench/load.py |
| 14,236 | grid_t_data/lobench/meta.json |
| 379,280,128 | grid_t_data/lobench/X.npy |
| 9,482,128 | grid_t_data/lobench/y.npy |
| 379,408 | grid_t_data/lobench/time.npy |
| 47,538 | grid_t_data/lobench/session.npy |
| 924 | grid_t_data/qlib_csi300_alpha158/load.py |
| 6,802 | grid_t_data/qlib_csi300_alpha158/meta.json |
| 1,297,813,392 | grid_t_data/qlib_csi300_alpha158/X.npy |
| 8,214,136 | grid_t_data/qlib_csi300_alpha158/y.npy |
| 120,568 | grid_t_data/qlib_csi300_alpha158/time.npy |
| 1,879 | grid_t_data/master/load.py |
| 16,095 | grid_t_data/master/last_day/meta.json |
| 2,606,378,656 | grid_t_data/master/last_day/X.npy |
| 11,793,696 | grid_t_data/master/last_day/y.npy |
| 11,793,696 | grid_t_data/master/last_day/y_h2.npy |
| 11,793,696 | grid_t_data/master/last_day/y_h7.npy |
| 11,793,696 | grid_t_data/master/last_day/y_h10.npy |
| 29,320 | grid_t_data/master/last_day/time.npy |
| 2,948,520 | grid_t_data/master/last_day/split.npy |
| 25,984 | grid_t_data/master/last_day/entities.npy |
| 113,344 | grid_t_data/master/window_8d/meta.json |
| 20,851,028,352 | grid_t_data/master/window_8d/X.npy |
| 11,793,696 | grid_t_data/master/window_8d/y.npy |
| 11,793,696 | grid_t_data/master/window_8d/y_h2.npy |
| 11,793,696 | grid_t_data/master/window_8d/y_h7.npy |
| 11,793,696 | grid_t_data/master/window_8d/y_h10.npy |
| 29,320 | grid_t_data/master/window_8d/time.npy |
| 2,948,520 | grid_t_data/master/window_8d/split.npy |
| 25,984 | grid_t_data/master/window_8d/entities.npy |
| 628 | grid_t_data/corporate_bonds/load.py |
| 4,056 | grid_t_data/corporate_bonds/meta.json |
| 85,252,952 | grid_t_data/corporate_bonds/X.npy |
| 1,052,632 | grid_t_data/corporate_bonds/y.npy |
| 8,848 | grid_t_data/corporate_bonds/time.npy |
| 1,692 | grid_t_data/option_panel/load.py |
| 3,584 | grid_t_data/option_panel/meta.json |
| 467,254,512 | grid_t_data/option_panel/X.npy |
| 101,577,168 | grid_t_data/option_panel/y.npy |
| 2,712 | grid_t_data/option_panel/time.npy |
| 2,712 | grid_t_data/option_panel/time_end.npy |
| 4,744 | grid_t_data/option_panel/checks/check_option_panel.py (IPCA source) |
| 2,606 | grid_t_data/_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model/tcn.py |
| 9,647 | grid_t_data/_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model/pytorch_lstm_ts.py |
| 9,855 | grid_t_data/_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model/pytorch_gru_ts.py |
| 9,164 | grid_t_data/_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model/pytorch_tcn_ts.py |
| 9,168 | grid_t_data/_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model/pytorch_transformer_ts.py |
| 12,217 | grid_t_data/_envs/qlib_venv/lib/python3.11/site-packages/qlib/contrib/model/double_ensemble.py |
| 79,983 | finance_intake_sources/fi2010/code_deeplob_ff14d7c/jupyter_pytorch/run_train_pytorch.ipynb |
| 4,150 | finance_intake_sources/fi2010/code_lobcast_v0_c2a81d1/src/models/translob/translob.py |
| 5,847 | finance_intake_sources/fi2010/code_tlob_f1c0af4/models/tlob.py |
| 2,899 | finance_intake_sources/fi2010/code_tlob_f1c0af4/models/mlplob.py |
| 3,951 | finance_intake_sources/fi2010/code_tlob_f1c0af4/models/binctabl.py |
| 2,576 | finance_intake_sources/fi2010/code_tlob_f1c0af4/models/bin.py |

Total: 27,508,768,487 bytes (27.5 GB). `grid_t_data/master/window_8d/X.npy` is 20,851,028,352 bytes of it.

The Qlib files are read as text. The per-time-step script executes their class definitions with
stand-ins for Qlib's own imports, so the `qlib` package is not installed on the server.

The MASTER source (`scratchpad/new_dataset_intake/grid_model_options_2026-12-02/T_web/master/`) is
tracked in git and arrives with `git pull`.

The per-series script writes its dataset cache under `GRID_OUT_ROOT/grid_per_series_scores/dataset_cache`.
Speck pairs are generated by the script, so there is no Speck file to copy.

## 2. Interactive GPU shell

```
srun --clusters=htc --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=04:00:00 --pty /bin/bash
```

## 3. Commands inside that shell

The data and output folders below are a proposal: `/data/stat-ecr/scat9264/grid_data` and
`/data/stat-ecr/scat9264/grid_out`. Replace both if the data was copied elsewhere.

```
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
mkdir -p /data/stat-ecr/scat9264/tmp_grid
export TMPDIR=/data/stat-ecr/scat9264/tmp_grid
```

Dry run of the package folder (resolves, downloads nothing into the folder, prints what it would install):

```
pip install --dry-run --target /data/stat-cadd/scat9264/grid_pkgs --only-binary=:all: aeon==1.3.0 tsfresh==0.21.2 pycatch22==1.0.2 statsmodels==0.14.6 scipy==1.15.3 numpy==1.26.4 pandas==2.2.0 scikit-learn==1.6.1 numba==0.61.0 esig
```

The real install, the same line without `--dry-run`:

```
pip install --target /data/stat-cadd/scat9264/grid_pkgs --only-binary=:all: aeon==1.3.0 tsfresh==0.21.2 pycatch22==1.0.2 statsmodels==0.14.6 scipy==1.15.3 numpy==1.26.4 pandas==2.2.0 scikit-learn==1.6.1 numba==0.61.0 esig
```

For the f41 scripts only, put the folder first on the path and set the two roots:

```
export PYTHONPATH=/data/stat-cadd/scat9264/grid_pkgs:$PYTHONPATH
export GRID_DATA_ROOT=/data/stat-ecr/scat9264/grid_data
export GRID_OUT_ROOT=/data/stat-ecr/scat9264/grid_out
```

The check, first without the smokes, then with them:

```
cd tests/experiments/framework
python f41_server_check.py --data-root /data/stat-ecr/scat9264/grid_data --out-root /data/stat-ecr/scat9264/grid_out --no-smoke
python f41_server_check.py --data-root /data/stat-ecr/scat9264/grid_data --out-root /data/stat-ecr/scat9264/grid_out --smoke-seconds 900 --smoke-combine one_at_a_time
```

`--smoke-seconds` and `--smoke-combine` have no default in the script. The values above are
proposals for a smoke only; smoke lines are marked `"smoke": true` and are never results.

If the check prints FAIL for `einops`, `matplotlib` or `seaborn`: the TLOB repo's `models/tlob.py`
imports all three at module level, so TLOB, MLPLOB and BiN-CTABL cannot be built without them. This
line installs them into the same folder:

```
pip install --target /data/stat-cadd/scat9264/grid_pkgs --only-binary=:all: einops matplotlib seaborn numpy==1.26.4 pandas==2.2.0
```

Where esig imports, step 7 of the check compares aeon's SignatureTransformer with the scripts' numpy
port on 4 random series (3 channels, 20 time steps). The transformation script's own
`--check-signatures-esig PYTHON` starts that Python with `-I`, which ignores `PYTHONPATH`, so it
does not see esig inside `grid_pkgs`.

## 4. Not checked from the Mac

- Whether `roughpy` (which esig needs) has a wheel for the server's Python 3.11 on Linux. The dry
  run answers it.
- Free space under `/data/stat-cadd` and `/data/stat-ecr`. `setup.sh` has a comment dated 2026-05-07
  saying the stat-cadd group quota was at 99.9%.
- `setup.sh` sets `NUMBA_NUM_THREADS=1` and `OMP_NUM_THREADS` to the allocated cores. aeon's numba
  code runs on one thread under that setting, which changes the measured seconds of aeon models.
