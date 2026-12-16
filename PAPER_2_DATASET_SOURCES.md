# Paper 2 — sources of the per-series and per-time-step datasets

Her words, 2026-12-02: "sources that are used for datasets need to go in paper 2 outline where
applicable. Or separate paper 2 sources/documentation. DO NOT make me go on a mad goose chase to
find these again." `PAPER_2_OUTLINE.md` names none of these datasets (checked 2026-12-16), so this
is the separate file, and it sits next to the outline.

Every term follows `VOCABULARY.md`. Paper 2 is the general paper, so a feature matrix on the
samples is a **view**. Per-series input is **sequence classification** (one label for each whole
series); per-time-step input is **sequence labelling** (one label at every time step).

What one section holds: the source paper, the files on disk and their stored shapes, what the
source's own preprocessing does, the metric the source scores on, and every published number with
where that number came from.

**No number here is a KIRBy score.** Nothing in this file was measured by fitting a model in KIRBy.
Each published number is quoted from the source named beside it.

Where each fact was read, and when:

| fact | read from | when |
|---|---|---|
| files, stored shapes, missing values, scaling, class coding | the module docstrings of `src/kirby/datasets/per_series.py` and `src/kirby/datasets/per_time_step.py`, and the registry notes in `tests/experiments/dataset_policy.py` | 2026-12-16 |
| sample counts, period counts, fold tables, published score tables | `/Volumes/seagate/claude_tmp/st_impl/map_datasets_per_series.md` and `map_datasets_per_time_step.md`, which measured them on 2026-12-15 | 2026-12-16 |
| corrections to those two maps | `/Volumes/seagate/claude_tmp/st_impl/map_check.md` | 2026-12-16 |

Marked NOT CHECKED below: anything neither of those sources opened at the publisher.

---

## The 29 dataset entries

A dataset with several tasks becomes one dataset entry per task, because KIRBy runs once per task
and each task gets its own hybrid (her words, 2026-12-14: "I envision it as KIRBy being run for
each task individually. like there would be a different hybrid per task"). One row of this table
is one dataset entry.

| entry | kind of input | source | samples | view, after the loader's reorder | metric |
|---|---|---|---:|---|---|
| `lsst` | per-series | PLAsTiCC light curves, UEA archive | 4,925 | (4 925, 36, 6) | accuracy |
| `ucr_crop` | per-series | UCR archive, satellite image series | 24,000 | (24 000, 46, 1) | accuracy |
| `beans_bats` | per-series | BEANS, bat calls | 10,000 | (10 000, 500, 20) | accuracy |
| `robo6` | per-series | RoBo6 rocket-body light curves | 7,080 | (7 080, 10 000, 2) | accuracy, macro F1 |
| `speck5` | per-series | Gohr's Speck32/64 benchmark, 5 rounds | 11,000,000 | (11 000 000, 16, 4) | accuracy |
| `speck6` | per-series | the same, 6 rounds | 11,000,000 | (11 000 000, 16, 4) | accuracy |
| `speck7` | per-series | the same, 7 rounds | 11,000,000 | (11 000 000, 16, 4) | accuracy |
| `fi2010_k10` | per-time-step | FI-2010 limit order book, 10 events ahead | 394,337 | 100 time steps x 144 features | macro F1 |
| `fi2010_k20` | per-time-step | the same, 20 events ahead | 394,337 | the same | macro F1 |
| `fi2010_k30` | per-time-step | the same, 30 events ahead | 394,337 | the same | macro F1 |
| `fi2010_k50` | per-time-step | the same, 50 events ahead | 394,337 | the same | macro F1 |
| `fi2010_k100` | per-time-step | the same, 100 events ahead | 394,337 | the same | macro F1 |
| `lobench` | per-time-step | LOBench A-share limit order book | 279,815 | 100 time steps x 40 features | macro F1 |
| `qlib_csi300_alpha158` | per-time-step | Qlib CSI300 Alpha158 | 859,230 | 20 time steps x 157 features | daily rank correlation |
| `master_last_day_h5` | per-time-step | MASTER CSI300, 5-day horizon | 1,056,888 | 8 time steps x 221 features | daily rank correlation |
| `master_last_day_h2` | per-time-step | the same, 2-day horizon | 1,052,643 | the same | daily rank correlation |
| `master_last_day_h7` | per-time-step | the same, 7-day horizon | 1,050,518 | the same | daily rank correlation |
| `master_last_day_h10` | per-time-step | the same, 10-day horizon | 1,047,872 | the same | daily rank correlation |
| `corporate_bonds` | per-time-step | corporate bond panel, next month's return | 106,265 | 12 time steps x 81 features | uncentred R2 |
| `option_panel_ret` | per-time-step | Goyal and Saretto option panel | 464,503 | 12 time steps x 46 features | uncentred R2 |
| `option_panel_ret_daily` | per-time-step | the same panel, task `ret_daily` | 464,503 | the same | uncentred R2 |
| `option_panel_ret_long_60_daily` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |
| `option_panel_ret_long_60m_daily` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |
| `option_panel_ret_short_60_daily` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |
| `option_panel_ret_short_60m_daily` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |
| `option_panel_ret_long_60` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |
| `option_panel_ret_long_60m` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |
| `option_panel_ret_short_60` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |
| `option_panel_ret_short_60m` | per-time-step | the same panel | 464,503 | the same | uncentred R2 |

Each entry also has a second row name in the experiments ledger, the entry's name followed by
`_tabular`, which is the same samples and labels with the transformation into vectors on.

Two things every per-series entry shares. The published train and test split of each source is
dropped: KIRBy uses its own group-aware folds. None of the five per-series sources has a missing
feature value (0 NaN measured in LSST, UCR Crop and RoBo6; Speck is generated bits; an MFCC of a
real waveform cannot be NaN), so no per-series view gets a missing-value rule.

One thing every per-time-step entry shares. One sample is one entity at one time step, and that
sample's input is the entity's last N time steps; samples with no label are dropped, and the folds
are walk-forward over the ordered periods.

## Which of her eight transformations each dataset gets

With the transformation into vectors on, every row of her transformation table is its own view of
the same samples. Two of the eight rows are large enough that a dataset's width decides whether
they can be computed at all, so the dataset entries fall into groups.

**How the limit is set.** `kirby.timeseries.transform_base.size_limit_for_job_memory` takes the
job's own `--mem` in GB and returns that same number as the size check's limit. The two are equal
because of the two units the number is counted in: f41's check counts the matrix as float64
(`f41_transform_to_vector_scores.py:672`), while `VectorView` hands back float32, so a view the
check measures at the job's memory occupies half of it. The search holds that view's training
block and its held-out block, which together are the whole sample count, so half the job is the
view and the other half is what the importance methods and the downstream model fit inside.

**The groups at a 128 GB job.** Probed 2026-12-16 with
`tests/experiments/st_transformation_sizes.py --job-memory-gb 128`, which asks each library how
many features it returns on two samples and computes nothing. One row is one dataset; the
gigabytes are the largest transformation that dataset is refused, as float64.

| group | dataset entries | refused | its size |
|---|---|---|---:|
| every transformation | `lsst` | none | — |
| all but signatures | `corporate_bonds`, `lobench`, the ten `option_panel_*` | Signatures | 258,822 to 543,570 GB |
| neither tsfresh nor signatures | the five `fi2010_*`, `qlib_csi300_alpha158`, the four `master_last_day_*`, `speck5`, `speck6`, `speck7` | tsfresh, all of it; tsfresh, selected features; Signatures | tsfresh 256.69 to 1,362.61 GB |

All five per-series datasets load with no argument as of 2026-12-16: `ucr_crop` builds one group
per pixel series (the archive rows hold a label and 46 time steps and nothing else, so nothing on
disk puts two rows together; LSST and Speck in the same file already build their groups the same
way), and `robo6` takes the `id` column of its `meta.csv`, 5,393 rocket bodies over 7,080 curves,
measured to carry one label and one rotation period each and never to cross the authors' own
published split. BEANS bats' audio was fetched and its (10 000, 500, 20) view built on 2026-12-16;
it loads as 10,000 calls in 7,634 groups. `ucr_crop`, `robo6` and `beans_bats` are not in the
probe table above, which was run before those three loaded.

**What decides the group.** The size of a transformation's matrix is its features per sample times
the number of samples, and tsfresh returns about 780 features per measurement (her own table's
figure). So the number that separates the groups is the samples multiplied by the measurements:

| dataset | samples | measurements | samples x measurements | tsfresh, as float64 |
|---|---:|---:|---:|---:|
| `lsst` | 4,925 | 6 | 29,550 | 0.17 GB |
| `corporate_bonds` | 106,265 | 81 | 8.6 M | 50.21 GB |
| `lobench` | 279,815 | 40 | 11.2 M | 70.12 GB |
| `option_panel_*` | 464,503 | 46 | 21.4 M | 124.65 GB |
| `fi2010_*` | 393,842 | 144 | 56.7 M | 355.26 GB |
| `qlib_csi300_alpha158` | 859,230 | 158 | 135.8 M | 850.40 GB |
| `master_last_day_*` | 1,056,888 | 221 | 233.6 M | 1,362.61 GB |
| `speck5`, `speck6`, `speck7` | 11,000,000 | 4 | 44.0 M | 256.69 GB |

A view the check refuses is recorded as failed for that dataset with its measured size and the run
goes on with the other views, which is what brief section 5 says.

---

# Per-series: sequence classification

## LSST

**Source paper.** The PLAsTiCC light curves as released in the UEA multivariate archive. The
published scores come from Middlehurst et al. 2026, "The Multiverse of Time Series Machine
Learning", arXiv 2603.20352, Tables 17-18.

**Files.** `<root>/lsst/lsst.npz`, 8.56 MB: `X` (4925, 6, 36) float64, `y` (4925,) dtype `<U2`,
`is_train`. The archive files it was built from are `<root>/lsst/raw/LSST/LSST_TRAIN.ts` and
`LSST_TEST.ts`. A copy of the published score table sits at
`<root>/lsst/source/multiverse/results/multiverse/accuracy_mean.csv`. `<root>` is
`KIRBY_BENCHMARKS_DIR`, else `$GRID_DATA_ROOT/benchmarks_protocol`, else
`/Volumes/seagate/benchmarks_protocol`.

**Stored shape and the view.** Stored (samples, features, time steps); the loader reorders it to
(4 925, 36, 6). The 6 passbands are the features and the 36 time steps are the sequence.

**The source's own preprocessing.** None beyond concatenating the two archive files and casting to
float64. The values are raw flux, −239,080 to 611,360, with 0 NaN. The archive keeps flux only: no
observation times, no flux errors and no redshift, so index j of one passband and index j of
another are not the same moment, and no view may difference two passbands at one index.

**Groups for the folds.** One group per light curve, 4,925 groups (approved by Adelaide,
2026-11-30, "Then yes").

**Metric.** Accuracy. 14 classes, very uneven: the smallest holds 14 curves and the largest 1,554,
so macro F1 is far below accuracy here.

**Published accuracies**, on the 2,466 archive test curves. One row is one published classifier.

| classifier | accuracy |
|---|---:|
| FreshPRINCE | 0.7028 |
| HC2 | 0.6740 |
| Catch22 | 0.6695 |
| Arsenal | 0.6577 |
| RDST | 0.6492 |
| QUANT | 0.6452 |
| MRHydra | 0.6427 |
| CIF-500 | 0.6367 |
| ROCKET | 0.6363 |
| DrCIF-500 | 0.6354 |
| RIST | 0.6273 |
| STC | 0.6131 |
| TDE | 0.5576 |
| 1NN-DTW | 0.5511 |
| majority class | 0.3151 |

The same table's networks score below the majority class on this dataset (H-InceptionTime 0.2068,
LITETime-MV 0.3593).

## UCR Crop

**Source paper.** UCR Time Series Classification Archive 2018. The published scores come from
Middlehurst, Schäfer and Bagnall 2024, "Bake off redux", Data Mining and Knowledge Discovery
38:1958-2031, results repository `time-series-machine-learning/tsc-bakeoff-2024` commit 779ee0c,
copies under `<root>/ucr_crop/bakeoff_779ee0c/`.

**Files.** `<root>/ucr_crop/raw/Crop/Crop_TRAIN.txt` (7,200 samples) and `Crop_TEST.txt` (16,800
samples), each line one label and 46 numbers.

**Stored shape and the view.** Univariate and stored 2-D, so the loader gives the feature axis
size 1: (24 000, 46, 1).

**The source's own preprocessing.** The archive ships the series already normalised, −1.014 to
1.051, and the bake-off classifiers take them as shipped. The README beside the files says
"Missing value: No", and `np.isnan` over both files is 0.

**Groups for the folds.** Her per-dataset intake sets them. The archive files carry no pixel
coordinate, so nothing geographic can be built from what is on disk. The loader takes groups as an
input with no default, and the entry is wired and registered and not run until she gives them.

**Metric.** Accuracy. 24 classes with exactly 300 training and 700 test samples each, so the
majority class is 1/24 = 0.0417.

**Published accuracies**, resample 0 (the archive's own train and test files), on the 16,800 test
samples. One row is one published classifier.

| classifier | accuracy |
|---|---:|
| InceptionTime | 0.7985 |
| DrCIF | 0.7799 |
| MultiRocket | 0.7796 |
| MR-Hydra | 0.7787 |
| QUANT | 0.7769 |
| R-STSF | 0.7760 |
| RDST | 0.7713 |
| FreshPRINCE | 0.7704 |
| MiniROCKET | 0.7663 |
| WEASEL-2 | 0.7610 |
| ROCKET | 0.7569 |
| TSF | 0.7545 |
| Hydra | 0.7366 |
| 1NN-DTW | 0.7105 |
| Catch22 | 0.6916 |

## BEANS bats

**Source paper.** BEANS, Hagiwara et al. 2022, arXiv 2210.12300. The audio is from Prat et al.
2017, Scientific Data 4:170143.

**Files.** `<root>/beans_bats/calls.csv`, 10,000 calls with a `group_60s` column. The grid itself
has to be built from 5.25 GB of audio first: the fetch step, the grid step and the MFCC settings
are in `src/kirby/datasets/per_series_beans_bats.py`. As of 2026-12-15 the folder holds only
`calls.csv` and `prat_meta/` — no audio, no archive, no stored grid — so the download is still
outstanding.

**Stored shape and the view.** (10 000, 500, 20): 500 time steps and 20 MFCC coefficients as the
features.

**The source's own preprocessing.** The grid is the source's own step before its summary
statistics: torchaudio MFCC, 20 coefficients x 500 frames at 250 kHz, FFT window 0.05 s, hop
0.01 s, as `tests/experiments/benchmarks/beans_bats_published.py` `mfcc_stats` does it (lines
194-212). The published classical baselines then reduce that grid to 80 summary statistics; KIRBy
takes the grid.

**Groups for the folds.** The `group_60s` column of `calls.csv`, 7,634 groups: calls whose
recording times are at most 60 s apart go into one group (her reply, 2026-11-20, "That sounds
good"). The published BEANS split is not grouped this way, and 977 of the 7,634 groups straddle
it.

**Metric.** Accuracy. 10 emitters, 1,000 calls each, so the majority class is 0.10.

**Published test accuracies**, BEANS Table 2, bat column. One row is one published model.

| model | accuracy |
|---|---:|
| logistic regression | 0.661 |
| SVM | 0.720 |
| decision tree | 0.474 |
| gradient boosting | 0.674 |
| XGBoost | 0.692 |
| best published overall | 0.816 |

The five classical models above read the 80 MFCC summary statistics, which is the closest
published analogue to a KIRBy run on this grid.

## RoBo6

**Source paper.** Kyselica et al. 2024, arXiv 2412.00544. Correction recorded 2026-12-14: RoBo6 is
rocket-body light curves, magnitude and phase, not radio.

**Files.** `<root>/robo6/arrays/mag.npy` and `phase.npy`, each (7 080, 10 000) float64, plus
`meta.csv` with the fields split, label, id, part, period. The arrays were built by the `lcdc`
package from the released per-track files under `<root>/robo6/raw/`.

**Stored shape and the view.** (7 080, 10 000, 2): 10,000 time steps, magnitude and phase as the
two features.

**The source's own preprocessing.** A fixed whole-dataset magnitude mean and standard deviation,
with phase hard-coded to 90/90. That is recorded and not applied: KIRBy's per-fold rule replaces
it, and only non-zero values are standardised so a 0 stays 0. 0 NaN. 60.7% of the values are
exactly 0.0, which is an empty grid bin or trailing padding, never a missing value.

**Groups for the folds.** Her per-dataset intake sets them. `meta.csv`'s `id` column holds 5,393
distinct values, one label and one period each, and is wired as the value she can pass; it is not
a default. The entry is wired and registered and not run until she gives the groups.

**Metric.** Accuracy, with macro F1 as the second number the source's table prints. 6 classes,
majority class 0.398.

**Published scores**, from the authors' own benchmark table,
`<root>/robo6/clones/RoBo6_Model_Comparison/README.md` lines 19-26: 10 runs each, mean ± standard
deviation, on the 1,404 published test curves. One row is one published model.

| model | accuracy | macro F1 |
|---|---|---|
| ALLWORTH | 0.559 ± 0.044 | 0.531 ± 0.024 |
| FURFARO | 0.628 | 0.552 |
| YAO | 0.672 | 0.601 |
| RESNET20 | 0.694 | 0.584 |
| ASTROCONFORMER | 0.725 | 0.677 |

⛔ No published RoBo6 model reads both channels at 10,000 time steps, which is what this view is.
ASTROCONFORMER and RESNET20 read magnitude only, FURFARO the first 500 magnitude time steps, YAO
magnitude folded into 200 phase bins, and ALLWORTH both channels pooled 8 non-zero time steps into
one (1,200 time steps).

## Speck at 5, 6 and 7 rounds

Three dataset entries, `speck5`, `speck6` and `speck7`, one per round count of the cipher.

**Source paper.** Gohr, CRYPTO 2019, ePrint 2019/037.

**Files.** None. Every ciphertext pair is generated by `src/kirby/datasets/per_series_speck.py`, a
copy of the port of Gohr's generator in
`tests/experiments/benchmarks/b11_speck_published.py`, checked against the Speck32/64 test vector
before any pair is drawn.

**Stored shape and the view.** (11 000 000, 16, 4) per entry: 16 bit positions as the sequence and
the 4 ciphertext words (L0, R0, L1, R1) as the features. Gohr's sizes, 10^7 training and 10^6 test
pairs per round count, pooled into one dataset for KIRBy's folds (her words, "gohr's sizes are
good").

**The source's own preprocessing.** None. The pairs are generated bits; two classes, balanced by
construction.

**Groups for the folds.** One group per sample, because each pair has its own key.

**Metric.** Accuracy.

**Published accuracies.** One row is one published model, and each of the three
number headings is one of the cipher's round counts.

| model | 5 rounds | 6 rounds | 7 rounds | source |
|---|---:|---:|---:|---|
| Gohr's ResNet | 0.929 | 0.788 | 0.616 | Gohr 2019, Table 2 |
| full difference distribution table | 0.911 | 0.758 | 0.591 | Gohr 2019, Table 2 |
| one residual block | 0.927 | 0.783 | 0.608 | Bacuieti, Batina and Picek 2022, Table 2 |
| LightGBM on the raw 64 bits | 0.7634 | — | — | Benamira et al. 2021, Table 9 |
| LightGBM on mask-probability features | 0.923 | — | — | Benamira et al. 2021, Table 9 |

The LightGBM row is the number closest to a feature-and-model pipeline. Nothing is published for a
tree or a feature set at 6 or 7 rounds, and the signal falls off steeply with the round count.

---

# Per-time-step: sequence labelling

The six panels are stored under `$GRID_DATA_ROOT/grid_t_data` (default
`/Volumes/seagate/grid_t_data`, `/data/stat-ecr/scat9264/grid_data/grid_t_data` on the server),
each as `X.npy` of (entities, time steps, features) float32 with labels NaN where there is none.
Every shape below was read from the `.npy` headers on 2026-12-16.

## FI-2010 — five dataset entries

`fi2010_k10`, `fi2010_k20`, `fi2010_k30`, `fi2010_k50`, `fi2010_k100`: the mid-price direction 10,
20, 30, 50 and 100 events ahead, which are `meta['tasks']`'s
`mid_price_direction_<k>_events` with `horizon_samples` 1, 2, 3, 5 and 10.

**Source paper.** Ntakaris et al. 2018, Journal of Forecasting 37(8):852-866,
doi 10.1002/for.2543, arXiv 1705.03233. Data:
`etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649`.

**Files.** `X.npy` (5, 147155, 144) float32, `y.npy` (5, 147155, 5) float32, `time.npy` structured
(147155,) with the fields day (int8, 1 to 10), date and sample_in_day, and `meta.json`.

**Stored shape and the view.** 5 stocks x 147,155 time steps x 144 features. One time step is one
snapshot, taken every 10 events. Features 1 to 40 are ask price, ask volume, bid price and bid
volume for levels 1 to 10. Nine features (1-based 130, 131, 132, 136, 137, 138, 142, 143, 144) are
0 everywhere. 46.4% of the (stock, time step) positions in the panel are padding. Slot i of a day is each stock's own i-th sample that
day, not a shared clock, so two stocks at the same time step index are not simultaneous. All 144
features are the one raw view: "FI-2010 at 40 features only" is one of her f41 cuts of 2026-12-09,
and none of those cuts applies to KIRBy.

**Look-back window.** N = 100 time steps, DeepLOB's window. The 495 samples with no full window
(the first 99 of each stock, all on day 1) are dropped at load, so every view shares its samples.

**Period.** The trading day, 10 days.

**The source's own preprocessing.** The stored values are the source's decimal-precision version:
the raw value divided by a fixed power of ten per feature. No statistic of the data is used except
that power, and the values are not z-scored. The published models use z-scores from the training
days, which the per-fold mean-and-standard-deviation rule reproduces (the published Train_CF_7
z-scores are reproduced to 1.6e-5 with ddof=1). No missing feature value sits at a position that holds data. No calendar
variables (decided 2026-12-14).

**Metric.** Macro F1. Three classes: 1 up, 2 stationary, 3 down. ⛔ DeepLOB's published F1 is
class-size weighted, not macro: its recall equals its accuracy in every row, which only weighted
averaging gives. Ntakaris, TABL, LOBCAST and TLOB report macro-type values; how each averages in
code is NOT CHECKED.

**Published F1, in percent.** One row is one published model, and each number heading is
the events-ahead horizon, which is the dataset entry. Setup 2 trains on days 1-7 and tests on days 8-10; Setup 1
trains on days 1..k and tests on day k+1, averaged over 9 values of k.

| model | 10 | 20 | 30 | 50 | 100 | source |
|---|---:|---:|---:|---:|---:|---|
| random forest | 48.7 | 46.3 | — | 51.2 | 53.9 | TLOB, arXiv 2502.15757, Table 3, Setup 2 |
| XGBoost | 62.4 | 59.6 | — | 65.3 | 67.6 | the same table |
| LSTM | 66.5 | 58.8 | — | 66.9 | 59.4 | the same table |
| MLP | 48.2 | 44.0 | — | 49.0 | 51.6 | the same table |
| DeepLOB | 71.1 | 62.4 | — | 75.4 | 77.6 | the same table |
| BiNCTABL | 81.1 | 71.5 | — | 87.7 | 92.1 | the same table |
| TLOB | 81.55 | 82.68 | — | 90.03 | 92.81 | the same table |
| DeepLOB, weighted F1 | 83.40 | 72.82 | — | 80.35 | — | arXiv 1808.03668, Table II, Setup 2 |
| LSTM, weighted F1 | 66.33 | 62.37 | — | 61.43 | — | the same table |
| ridge | 41.0 | 44.0 | 43.3 | 42.7 | 41.6 | Ntakaris, arXiv 1705.03233, Table 7, Setup 1 |
| SLFN | 32.7 | 32.7 | 38.9 | 45.9 | 41.0 | the same table |

`fi2010_k30` is published in Ntakaris Table 7 only. A macro F1 near 26 means the model predicts one
class.

## LOBench

One dataset entry, `lobench`: the task `trend_h5_th0.0003`.

**Source paper.** Zhong, Lin and Yang, arXiv 2505.02139 (v1). Data:
`huggingface.co/datasets/mythezone/LOBench-A-share-processed`, revision
`tbd-accepted-20261027`.

**Files.** `X.npy` (50, 47410, 40) float32, `y.npy` (50, 47410) float32, `time.npy` int64 seconds
from midnight of relative day 1, `session.npy` int8, `meta.json`.

**Stored shape and the view.** 50 assets x 47,410 time steps x 40 features, where one time step is
a 3-second state. Feature order BidPrice10..1, AskPrice1..10, BidVolume10..1, AskVolume1..10.
Labels exist only at every 8th state from the 100th state of a session, which is why there are
279,815 labelled samples and not 2,330,520 (asset, time step) positions holding data.

**Look-back window.** N = 100 time steps, about 5 minutes, kept inside one session. Every labelled
sample has a full window inside its session.

**Period.** The trading day, 10 days. Whether day d is the same date for every asset is not stated
by the source.

**The source's own preprocessing.** `X` as released was ALREADY scaled by the source, per asset,
from days 1 to 7: one mean and standard deviation over all 20 price features together and one over
all 20 volume features together. The statistics are in
`meta['normalization_training_only'][asset]`, so it can be undone exactly. The source had also
forward-filled gaps of at most 30 s, and no missing feature value sits at a position that holds
data. No dates exist,
so none of the six calendar variables can be built.

⛔ OPEN, and she has not answered: KIRBy's outer folds 0 and 1 test on days 6 and 7, which are
inside the statistics the source fitted. The brief lists the option panel, RoBo6 and MASTER as the
exceptions to "the training data of each fold only" and does not mention LOBench. The loader
returns `X` as released and the preprocessing path for it takes an argument with no default.

**Metric.** Macro F1: the source selects on `macro_f1` and reports it
(`train_representation_baselines.py:1167, 1826`). Three classes: −1 down 35,266 samples, 0
stationary 209,312, 1 up 35,237.

**Published score.** ⛔ NONE for this 50-asset panel. The release README, the code README and the
config hold no score; arXiv 2505.02139 v1 uses another protocol (threshold 0.0001, classes
balanced, cross-entropy in the figures), and the accepted paper's score tables are NOT CHECKED.
The only reference point is the constant predictor: always "stationary" gives accuracy 0.748 and
macro F1 0.285.

## Qlib CSI300 Alpha158

One dataset entry, `qlib_csi300_alpha158`: the task `LABEL0`, which is
`Ref($close, -2)/Ref($close, -1) - 1`, the close of day t+2 over the close of day t+1, minus 1.

**Source paper.** Yang et al. 2020, arXiv 2009.11189. Published scores:
`github.com/microsoft/qlib`, `examples/benchmarks/README.md`, Alpha158 table, 20 runs each; local
copy at
`scratchpad/new_dataset_intake/grid_model_options_2026-12-02/T_web/qlib/README.md`. Data:
`github.com/SunsetWolf/qlib_dataset` release v2.

**Files.** `X.npy` (682, 3011, 158), `y.npy` (682, 3011), `time.npy` 'YYYY-MM-DD' strings `<U10`,
`entities.npy`, `row_present.npy`. The copy where VWAP0 is empty in every sample, never
`with_vwap/`.

**Stored shape and the view.** 682 stocks x 3,011 trading days x 158 features. VWAP0, feature index
12, is 100% missing and is dropped, leaving 157 features in the view. The label mean is 0.00024 and
its standard deviation 0.0278.

**Look-back window.** N = 20 days. No sample is lost: a stock outside the CSI300 has no row, and
windows near index entry are filled by the calendar rule.

**Period.** The trading day. 3 of the 3,011 days carry no label (2019-04-25, 2019-04-26,
2019-04-29).

**The source's own preprocessing.** Two different rules, and the source applies them by model
family. For trees the LightGBM configuration lists no processor, so a missing value goes in as it
is. For networks `pyqlib` 0.9.7 subtracts each feature's training median, divides by 1.4826 times
its training median absolute deviation, clips to [−3, 3], and fills what is still missing with the
training median. Missing shares among labelled samples: ROC10 2.1%, ROC20 2.4%, ROC30 2.7%, ROC60
3.3%, every other feature under 2%, 0.43% overall once VWAP0 is left out.

⛔ OPEN, and she has not answered: the source z-scores or rank-normalises its TRAINING LABELS per
day (`CSZScoreNorm` for LightGBM, `CSRankNorm` for the LSTM), during training only. The label files
hold raw labels and the loader returns them as stored. The argument for a training-label transform
has no default.

**Metric.** Daily rank correlation (Rank IC): the mean over days of the Spearman correlation across
stocks (`qlib` `contrib/eva/alpha.py:160`).

**Published scores.** One row is one published model; IC is the daily Pearson correlation and Rank
IC the daily Spearman one.

| model | IC | Rank IC |
|---|---:|---:|
| LightGBM | 0.0448 | 0.0469 |
| XGBoost | 0.0498 | 0.0505 |
| DoubleEnsemble | 0.0521 | 0.0502 |
| Linear | 0.0397 | 0.0472 |
| MLP | 0.0376 | 0.0429 |
| LSTM (20 features) | 0.0318 | 0.0435 |
| GRU (20 features) | 0.0315 | 0.0428 |
| Transformer | 0.0264 | 0.0407 |
| TRA | 0.0440 | 0.0540 |

The published test period is 2017-01-01 to 2020-08-01, which is inside KIRBy's outer fold 4 and
overlaps fold 3 from 2017-01.

## MASTER — four dataset entries

`master_last_day_h5`, `master_last_day_h2`, `master_last_day_h7`, `master_last_day_h10`: the return
horizon in trading days, label `Ref($close, -h)/Ref($close, -1) - 1`.

**Source paper.** Li et al., AAAI 2024, doi 10.1609/aaai.v38i1.27767, arXiv 2312.15235,
`github.com/SJTU-DMTai/MASTER`. The 2, 7 and 10-day labels were rebuilt from the community data at
`github.com/chenditc/investment_data`, release 2026-12-02; the rebuilt 5-day label agrees with the
authors' own file within 1e-4 on 99.999% of samples.

**Files.** `R/master/last_day/`: `X.npy` (808, 3649, 221), 2.61 GB; `y.npy` (the 5-day label),
`y_h2.npy`, `y_h7.npy`, `y_h10.npy`, each (808, 3649); `time.npy` datetime64[D]; `split.npy` int8;
`entities.npy`. ⛔ `window_8d/X.npy` (20.9 GB) holds the same values flattened and is never loaded
for the raw view.

**Stored shape and the view.** 808 stocks x 3,649 trading days x 221 features. Features 158 to 220
are market values, equal for every stock of a day.

**Look-back window.** N = 8 days, the window MASTER itself sees. No sample is lost.

**Period.** The trading day, 3,649 days, every day labelled.

**The source's own preprocessing.** The released files are already scaled by the source: the median
and median absolute deviation over 2008-01-01 to 2020-03-31, clipped to [−3, 3], with missing
values set to 0 (MASTER README). No missing values remain. KIRBy's outer folds 0 to 3 test between
2010-07 and 2020-07, inside that date range, and the statistics are not in the files, so this
cannot be undone; it is recorded, not fixed.

⛔ OPEN, and she has not answered: the source drops the 2.5% largest and smallest TRAINING LABELS
per day and z-scores them, during training only. The label files hold raw labels. The argument for
a training-label transform has no default.

**Label counts and the walk-forward gap.** One row is one dataset entry.

| entry | horizon, trading days | labelled samples | label standard deviation | training samples the gap drops, folds 0 to 4 |
|---|---:|---:|---:|---|
| `master_last_day_h5` | 5 | 1,056,888 | 0.0557 | 1431, 1475, 1130, 1425, 1499 |
| `master_last_day_h2` | 2 | 1,052,643 | 0.0273 | 580, 586, 421, 572, 600 |
| `master_last_day_h7` | 7 | 1,050,518 | 0.0682 | 1984, 2059, 1532, 1989, 2097 |
| `master_last_day_h10` | 10 | 1,047,872 | 0.0829 | 2803, 2941, 2211, 2829, 2994 |

**Metric.** Daily rank correlation. The source reports IC, the daily Pearson correlation, as well,
and the scores on the released files are IC, so the daily Pearson value is a second number to
report.

**Published scores.** One row is one published measurement; the last column says which data it was
measured on.

| model | IC | Rank IC | measured on | source |
|---|---:|---:|---|---|
| MASTER | 0.0592 | — | the released files, CSI300 | repository `model/performance.xlsx`, 5 seeds |
| MASTER | 0.058 | — | the released files | Guo 2026, arXiv 2609.08106 |
| XGBoost / LightGBM / LSTM | 0.049 / 0.052 / 0.040 | — | the released files, not confirmed | StockMamba, doi 10.3390/math14111859 |
| XGBoost | 0.051 | 0.050 | the authors' company data, NOT these files | MASTER, Table 1 |
| LSTM | 0.049 | 0.051 | the same company data | MASTER, Table 1 |
| MASTER | 0.064 | 0.076 | the same company data | MASTER, Table 1 |

The first three rows were copied from `INTAKE_STEPS.md` part 7 and are NOT CHECKED at source. The
published test period is 2020-07-01 to 2022-12-30, which is KIRBy's outer fold 4, so fold 4 is the
only one with a published counterpart. ⛔ No IC of any kind is published for horizons 2, 7 and 10:
the supplement shows returns only, in a figure.

## Corporate bonds

One dataset entry, `corporate_bonds`: the task `nextretexcwins`, next month's winsorised excess
return, as a fraction.

**Source paper.** Bell, Kakhbod, Lettau and Nazemi, NBER working paper w33320; Journal of Financial
Economics 181 (2026) 104294, doi 10.1016/j.jfineco.2026.104294. Data: Mendeley
doi 10.17632/nsv3w5svp7.2.

**Files.** `X.npy` (1207, 218, 81), `y.npy` (1207, 218), `time.npy` 'YYYY-MM-DD' strings (the first
of each month, 2002-07 to 2020-08, no month skipped), `weight_me.npy`, `row_present.npy`,
`entity_ids.npy`.

**Stored shape and the view.** 1,207 bonds x 218 months x 81 features. The 81 features are the
source's own selection; the loader reads the list from the panel's `meta.json` and nothing is
hard-coded. The label mean is 0.00225 and its standard deviation 0.0233. Every (bond, month) position
that holds data is labelled: 106,265 samples.

**Look-back window.** N = 12 months. No sample is lost.

**Period.** The month, 218 months, 311 to 624 bonds per month.

**The source's own preprocessing.** A StandardScaler fitted on the training months, which ignores
missing values, then two different fills by model family: the tree models (EBM, random forest,
XGBoost) get the scaled values with the missing values still in them, and the linear models get
that month's median over bonds and then 0, which is the training mean because the scaling came
first. 5.41% of the feature values are missing; 24 features miss between 15.4% and 24.1% (levmkt
24.1%, chgprof 21.2%, dureq and nime 19.7%, atbe and beme 18.4%, mom 18.1%), and the 40
market-level features miss none.

The source also trains with `weight_me`, each bond's market-value share of the month, and tests
unweighted. The brief does not mention weights, so KIRBy trains unweighted: one stated difference
from the source.

**Metric.** Uncentred R2, pooled over bond-months, in percent, which is the source's own
`py/bonds_metrics.py`:

```python
def r2_score(y_real, y_pred): return 1 - ((y_real - y_pred)** 2).values.sum() / (y_real**2).values.sum()
```

sklearn's `r2` is a different number: it subtracts the mean of the label.

**Published test uncentred R2, in percent.** NBER w33320 Table 2, and the source notebook's steps
44 to 47. One row is one published model.

| model | uncentred R2, percent |
|---|---:|
| random forest | 13.34 |
| EBM | 12.10 |
| XGBoost | 11.97 |
| LASSO | 7.99 |
| OLS | −2.34 |

No LSTM is published. The authors reach these after tuning on a validation year. Their split is
train 2002-07 to 2010-06, validation to 2011-06, test 2011-07 to 2020-08, which is month indices
108 to 217; KIRBy's outer folds 2, 3 and 4 together cover months 110 to 217, so those three folds
pooled are the comparable number and folds 0 and 1 have no published counterpart.

## Option panel — ten dataset entries

`option_panel_ret`, `option_panel_ret_daily`, `option_panel_ret_long_60_daily`,
`option_panel_ret_long_60m_daily`, `option_panel_ret_short_60_daily`,
`option_panel_ret_short_60m_daily`, `option_panel_ret_long_60`, `option_panel_ret_long_60m`,
`option_panel_ret_short_60`, `option_panel_ret_short_60m`: `meta['tasks']`, all regression on the
same 464,503 labelled samples.

**Source paper.** Goyal and Saretto 2025, Review of Financial Studies 38(6):1783-1821,
doi 10.1093/rfs/hhae087. Data: Harvard Dataverse doi 10.7910/DVN/4LD1N0.

**Files.** `X.npy` (7862, 323, 46), `y.npy` (7862, 323, 10), `time.npy` datetime64[D] (the feature
date), `time_end.npy` (the end of the return period), `permno.npy`, `rf.npy`, `div_dummy.npy`.

**Stored shape and the view.** 7,862 stocks x 323 months x 46 features. Label standard deviation
0.062 to 0.064 for the five `_daily` tasks and 0.107 to 0.109 for the others; the tails are heavy
(`ret_daily` runs from −0.96 to 5.63). `ret_long_60` and `ret_long_60m` differ by 0.0 at every
labelled sample, measured 2026-12-15, so their scores will be the same; both are kept because both
are her tasks.

**Look-back window.** N = 12 months. No sample is lost. ⛔ 1,658,351 (stock, month) positions hold data and only
464,503 of them are labelled; an unlabelled month that holds data holds stock features only, with 15 option features
(Moneyness, Bid-ask spread, Open interest, Delta, Vega, Gamma, Volume, Option price, MFvol, MFskew,
MFkurt, RV − IV, RV − MFvol, Rskew − MFskew, Rkurt − MFkurt) under 5% filled. Those positions count as holding
data, so the window rule does not replace them and those features become 0.

**Period.** The month, 323 months, 996 to 1,979 labelled stocks per month.

**The source's own preprocessing.** The source's own rank-to-normal-score transform, applied to
every model: within each month, each feature's finite values are ranked over all stocks with a
value that month, labelled or not, the ranks are mapped to a normal score, and what is still
missing is set to 0 (`package_data_all_greeks.m:57-80`, ported as
`load.gs25_rank_transform`). It appends a 47th constant feature, which is dropped. It uses that
month's values only, so it is computed once for the whole panel with no leakage and no per-fold
fit, and it replaces the mean-and-standard-deviation scaling. 14.9% of the feature values among
labelled samples are missing; MFvol and the five features built from it miss 79%. The source has no
tree model and never passes a missing value to one.

⛔ OPEN, and she has not answered: the gap between training and test. By its own dates the label at
month t ends 3 to 5 days BEFORE the feature date of month t+1, so no label reaches into a test
month and the gap drops 0 samples; the brief's "one label horizon before each test fold" drops one
month. `load_option_panel` takes `label_horizon_periods` with no default.

**Metric.** Uncentred R2, the same function as corporate bonds (`IPCA_oos.m`:
`1 - sum(err^2)/sum(R^2)`).

**Published scores.** ⛔ NO FORECAST SCORE IS PUBLISHED for this panel, for any of the ten tasks.
What exists is the IPCA total R2 for `ret_daily`, which uses the factor return of the test month
itself and is therefore not a forecast score. One row is one number of factors K.

| K | IPCA total R2, percent |
|---:|---:|
| 1 | 6.70 |
| 2 | 8.74 |
| 3 | 9.32 |
| 4 | 9.77 |
| 5 | 10.26 |

Source: Review of Financial Studies 2025, Table 2 panel B, taken from the panel's `meta.json`.

The nearest published forecast evidence is on a different dataset of single options: Bali,
Beckmeyer, Moerke and Weigert, Review of Financial Studies 2023, reported second-hand as "more than
2.5%"; their own tables are NOT CHECKED.

Reference points measured on this panel on 2026-12-15, not published: predicting each task's
overall mean gives an uncentred R2 of 1.2% (`ret_daily`), 2.7% (`ret_long_60_daily` and
`ret_long_60m_daily`), 1.0% (`ret_long_60` and `ret_long_60m`), 0.4% (`ret`), and 0.3% and 0.1%
(the short tasks).

The published test months are indices 161 to 322, refitted monthly; KIRBy's outer folds 2, 3 and 4
are months 164 to 322.
