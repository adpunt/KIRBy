# Final model lists and hyperparameter options for grid input, 2026-12-02

**Framework experiment f41** (scripts in tests/experiments/framework/f41_*). It uses each dataset's published
train/test split once, as the dataset's authors did. Her words, 2026-12-03: "these are standalone scripts meant to
mimic the authors", "USE THEIR SPLITS". This is NOT a decision about folds in the KIRBy framework (src/kirby/,
find_best_hybrid, run_dataset.py). Never carry "one split, no folds" into src/ or any other experiment.

Per-series (S) = one label per whole time series. Per-time-step (T) = one label at every time step.
Her changes of 2026-12-02 applied: LSTM/GRU no 100 cells; Gohr adds depth 5; Transformer adds width 256;
LITETime adds 7 networks; attention pooling 1 and 4 heads; per-time-step DNN rows added; per-time-step tree and
vector models = LightGBM, XGBoost, random forest, DoubleEnsemble, IPCA (no CatBoost).
Her goal (2026-12-02): "test everything in the final lists with the appropriate datasets, and from those results
I'll define default fast and full tier models. So I need to keep track of timing as well as performance".

Unlisted hyperparameters are the library's defaults. A "/" separates options from different sources.

## Per-series models

Networks:
- DNN on the flattened grid
- Wang 2017 MLP on the flattened grid
- Attention pooling over time steps, then a linear layer (1 head; 4 heads)
- FCN
- ResNet
- Gohr ResNet (depth 1; depth 5; depth 10)
- Inception, one network
- InceptionTime (five Inception networks)
- LITE, one network
- LITETime (five LITE networks; seven LITE networks)
- LSTM (8; 64; 128 cells)
- GRU (8; 64; 128 cells)
- Transformer (width 128; width 64; width 256)

Interval models:
- TSF, RISE, STSF, R-STSF, CIF, DrCIF, QUANT

Transformations into vector-based modelling, capped at random forest (her words: "let's cap that at RF testing"):
- quantiles (QUANT), tsfresh all, TSF set (mean, standard deviation, slope), tsfresh selected, catch22, Signatures
  - f41 runs tsfresh selected on tsfresh's "efficient" set only. Her words, 2026-12-04: "sure do efficient for now, this is a basic test. make note that this has to be expanded for actual kirby". For KIRBy, tsfresh selection must be expanded.

Per-series datasets for local testing (not the final set): LSST; Speck at 5, 6 and 7 rounds; RoBo6; UCR Crop.
BEANS bats has no per-time-step grid on disk.

### Per-series networks, hyperparameter options

Source keys: W17 Wang 2017; R19 Ismail Fawaz 2019 review; IT20 InceptionTime 2020; LITE journal extension
(arXiv 2409.02869); K18/K19 LSTM-FCN and MLSTM-FCN; Z21 Zerveas 2021; G19 Gohr's deep_speck code; aeon 1.3.0;
tsai 0.4.0. KIRBy = src/kirby/models/dnn.py.

| network | hyperparameter | options (source) |
|---|---|---|
| DNN, flattened | all | 256/128/64, dropout 0.2, Adam 0.001, ≤200 epochs, patience 20, batch 256 (KIRBy). Only one value |
| MLP, flattened | layers | 3 × 500. Only one value |
| | dropout | 0.1/0.2/0.2/0.3 (R19, aeon) / 0.1/0.2/0.2 (tsai) |
| | optimizer | Adadelta lr 0.1 (W17) / Adadelta lr 1.0 (R19) / Adam 0.001 (tsai) |
| | epochs | 5,000 (R19) / 2,000 (aeon) |
| | batch | 16 (R19, aeon) / 64 (tsai) |
| Attention pooling | heads | 1 / 4 (no published source; her decision 2026-12-02: "1 and 4 is fine") |
| FCN | filters | 128, 256, 128. Only one value |
| | kernels | 8, 5, 3 (W17, R19, aeon) / 7, 5, 3 (tsai) |
| | optimizer | Adam 0.001. Only one value |
| | epochs | 2,000. Only one value |
| | batch | 16 (R19, aeon) / 64 (tsai) |
| ResNet | blocks | 3 blocks × 3 convolutions. Only one value |
| | filters | 64, 128, 128 (W17, aeon, tsai) / 64 throughout (R19) |
| | kernels | 8, 5, 3 (R19, aeon) / 7, 5, 3 (tsai) |
| | Adam learning rate | 0.001 (W17, R19) / 0.01 (aeon) |
| | epochs | 1,500. Only one value |
| | batch | 16 (R19) / 64 (aeon, IT20) |
| Gohr ResNet | depth | 1 (G19 default, published networks) / 5 (G19 make_resnet default) / 10 (G19 5-round script) |
| | filters, kernel | 32, 3. Only one value |
| | dense layers | 64, 64. Only one value |
| | L2 | 1e-4 / 1e-5 (both G19) |
| | learning rate | cyclic 0.002 → 0.0001 every 10 epochs. Only one value |
| | epochs | 200 (G19 5-round script) |
| | batch | 5,000. Only one value |
| Inception / InceptionTime | depth | 6 (IT20, aeon, tsai) / 9 (IT20's second best) |
| | filters | 32 / 16 (IT20's second best) |
| | kernels | 40/20/10 (IT20, aeon) / 32/16/8 (IT20's second best) |
| | bottleneck | 32 / 64 (IT20's second best) |
| | networks in ensemble | 1 / 5 (IT20, aeon) |
| | epochs | 1,500. Only one value |
| | batch | 64 / 32 (IT20's second best) |
| LITE / LITETime | filters | 32. Only one value |
| | kernels | 40, halved per layer. Only one value |
| | dilation | 1, 2, 4. Only one value |
| | networks in ensemble | 1 / 5 (LITE, aeon) / 7 (LITE says it may be better) |
| | epochs | 1,500 (LITE, aeon) |
| | batch | 64. Only one value |
| LSTM, GRU | cells | 8 / 64 / 128 (K18, K19) / 64 (aeon, regression only) |
| | dropout | 0.8 (K18, K19) / 0 (tsai) / 0.2 (aeon) |
| | Adam learning rate | 0.001 → 0.0001 (K18) / 0.001 (tsai, aeon) |
| | epochs | 2,000 (K18) / 250 (K19) / 100 (aeon) |
| | batch | 128 (K18, K19) / 32 (aeon) |
| Transformer | width (d_model) | 128 (Z21 default, tsai) / 64 / 256 (Z21 per-dataset table) |
| | heads | 16 (Z21 default, tsai) / 8 (Z21 per-dataset table) |
| | layers | 3 / 1 (Z21 per-dataset table) |
| | feed-forward | 256 / 512 (Z21 per-dataset table) |
| | dropout | 0.1. Only one value |
| | optimizer | RAdam 0.001 (Z21 README) / Adam 0.001 (Z21 code default) |
| | epochs | 400 (Z21 code default, training from scratch) |
| | batch | 128 / 64 / 32 (Z21) |

### Per-series interval models, hyperparameter options

Source keys: paper; HC2 HIVE-COTE 2.0; redux bake off redux config or README; authors' code; aeon 1.3.0.

| model | hyperparameter | options (source) |
|---|---|---|
| TSF | trees | 500 (paper, HC2, redux) / 200 (aeon) |
| | intervals | √(series length) per tree (redux, aeon) |
| | min interval | 1 (paper) / 3 (aeon) |
| RISE | trees | 500 (paper, HC2, redux) / 200 (aeon) |
| | min interval | 16 (redux) / 3 (aeon) |
| | autocorrelation lags | 100. Only one value |
| STSF | trees | 500 (authors, HC2, redux) / 200 (aeon) |
| | min interval | 2 (authors) / 3 (aeon) |
| R-STSF | trees | 500 (paper, authors, redux) / 200 (aeon) |
| | interval-extraction runs | 50. Only one value |
| | base trees | extra trees, √features per split (paper, authors, aeon) / random-forest trees with √features or all features, extra trees with 1 feature (tested in the paper) |
| CIF | trees | 500 (paper, HC2, redux README) / 200 (aeon, and the redux run itself) |
| | max interval | full series (paper, aeon) / half the series (HC2, redux README) |
| | statistics per tree | 8. Only one value |
| DrCIF | trees | 500 (HC2, redux) / 200 (aeon) |
| | max interval | half the series. Only one value |
| | statistics per tree | 10. Only one value |
| QUANT | trees (extra trees) | 200 (paper, redux, aeon) / 50 and 800 (tested in the paper) |
| | features per split | 10% (paper, aeon) / √features and 20% (tested in the paper) |
| | interval depth | 6 / 4 and 8 (tested in the paper) |
| | quantile divisor | 4 / 2, 8 and 16 (tested in the paper) |

## Per-time-step models

Networks:
- DNN at each time step, on that time step's features
- DeepLOB
- TransLOB
- TLOB
- MLPLOB
- BINCTABL
- LSTM (hidden 64; 256)
- GRU (hidden 64; 256)
- TCN (5 layers, kernel 7; 3 layers, kernel 3)
- Transformer (width 64; width 256)
- MASTER
- Per-series networks on each window (the last N time steps before each label, treated as one per-series sample),
  no source on these datasets: Wang 2017 MLP, attention pooling (1 head; 4 heads), FCN, ResNet, Gohr ResNet
  (depth 1; depth 5; depth 10), Inception, InceptionTime, LITE, LITETime

Tree and vector models:
- LightGBM, XGBoost, random forest, DoubleEnsemble, IPCA

Interval models (on each window, no source on per-time-step data):
- Classifiers, for FI-2010 and LOBench: TSF, RISE, STSF, R-STSF, CIF, DrCIF, QUANT
- Regressors, for Qlib, MASTER, bonds and options: TSF, RISE, CIF, DrCIF, QUANT

Per-time-step datasets for local testing (not the final set): FI-2010; Qlib CSI300 Alpha158; corporate bonds
(81 features, selected from metadata); option panel (10 separate tasks); LOBench; MASTER (last day, 221
features; full 8-day window, 1,768 features: two views).

### Per-time-step networks, hyperparameter options

Source keys: DL19 DeepLOB; TL20 TransLOB; LC24 LOBCAST Table 5 ("FI-2010 / LOBCAST 2021-22" where they differ);
TLOB25 TLOB paper; LB LOBench release config; Q Qlib Alpha158 configs; M24 MASTER paper and code; MS MASTER
supplementary baselines; KIRBy src/kirby/models/dnn.py.

| network | hyperparameter | options (source) |
|---|---|---|
| DNN at each time step | hidden layers | 256, 128, 64 (KIRBy) / 256 (Q) |
| | dropout | 0.2 after each layer (KIRBy) / 0.05 on the input and before the output (Q) |
| | activation | ReLU (KIRBy) / LeakyReLU 0.1 with batch norm (Q) |
| | optimizer | Adam 0.001 (KIRBy) / Adam 0.002, weight decay 2e-4 (Q) |
| | training length | ≤200 epochs, patience 20 (KIRBy) / ≤8,000 steps, stop after 50 checks without gain, one check every 20 steps (Q) |
| | batch | 256 (KIRBy) / 8,192 (Q) |
| DeepLOB | layers | 3 convolutions of 16 filters, Inception of 32, LSTM of 64. Only one value |
| | window | 100 events (DL19, LC24) |
| | Adam learning rate | 0.01 (DL19, LC24) |
| | batch | 32 (DL19, LC24) |
| | epochs | about 100, stopping after 20 epochs without gain (DL19) / 100 (LC24) |
| TransLOB | layers | 5 dilated causal convolutions, kernel 2; 2 transformer blocks, 3 heads, inner size 60; dropout 0.1. Only one value |
| | window | 100 events. Only one value |
| | Adam learning rate | 1e-4 (TL20, LC24 FI-2010) / 1e-3 (LC24 2021-22) |
| | batch | 32 (TL20, LC24 FI-2010) / 128 (LC24 2021-22) |
| | epochs | 150 (TL20, LC24 FI-2010) / 100 (LC24 2021-22) |
| TLOB | window | 128 events (TLOB25's pick; it searched 64, 128, 256, 384, 512) |
| | layers | 4 (TLOB25's pick; it searched 2, 3, 4, 6) |
| | heads | 1 (TLOB25 found no difference between 1, 2 and 4) |
| | width | 96 (LB) |
| | learning rate | 1e-4 (TLOB25) / 3e-4 (LB) |
| | batch | 128 (LB) |
| | epochs | until convergence (TLOB25) / 18, patience 6 (LB) |
| MLPLOB | window, layers, learning rate | 384 events, 3 layers, Adam 3e-3 (TLOB25). Only one value |
| BINCTABL | window | 10 events. Only one value |
| | Adam learning rate | 1e-3. Only one value |
| | batch | 128 / 32 (LC24 FI-2010 / 2021-22) |
| | epochs | 200. Only one value |
| LSTM | hidden size | 64 (Q) / 256 (MS) |
| | layers | 2 (Q, MS) |
| | learning rate | 1e-3 (Q, MS, LC24 FI-2010) / 1e-4 (LC24 2021-22) |
| | batch | 800 (Q) / 32 / 64 (LC24) |
| | epochs | 200, stop after 10 epochs without gain (Q) / 100 (LC24) |
| | window | 20 days (Q) / 100 events (LC24) |
| GRU | hidden size | 64 (Q) / 256 (MS) |
| | layers | 2 (Q, MS) |
| | learning rate | 2e-4 (Q) / 1e-4 (MS) |
| | batch | 800 (Q) |
| | epochs | 200, stop after 10 (Q) |
| | window | 20 days (Q) |
| TCN | layers | 5 (Q) / 3 (MS) |
| | channels | 32 (Q, MS) |
| | kernel | 7 (Q) / 3 (MS) |
| | dropout | 0.5 (Q) |
| | learning rate | 1e-4 (Q, MS) |
| | batch | 2,000 (Q) |
| | window | 20 days (Q) |
| Transformer | width | 64 (Q) / 256 (MS) |
| | heads | 2 (Q) |
| | layers | 2 (Q) / 1 (MS) |
| | learning rate | 1e-4 (Q, MS) |
| | batch | 8,192 (Q) |
| | epochs | 100, stop after 5 (Q) |
| | window | 20 days (Q) |
| MASTER | width | 256 (M24's pick; it tuned over 128, 256, 512) |
| | heads | 4 over time, 2 across stocks. Only one value |
| | dropout | 0.5. Only one value |
| | market-guidance gate setting (β) | 5 for CSI300, 2 for CSI800 (M24) |
| | Adam learning rate | 1e-5 (M24's pick; it tuned over 1e-3 to 1e-6) |
| | batch | all stocks on one day. Only one value |
| | epochs | at most 40 (M24 paper and yaml) / 1 (shipped main.py) |
| | window | 8 days (M24) / 4 and 16 days (M24 supplementary) |
| | label horizon | 5 days (M24) / 2, 7 and 10 days (M24 supplementary) |

Per-series networks on each window use the per-series network table, plus the window row of the interval table below.

### Per-time-step tree and vector models, hyperparameter options

Source keys: Q Qlib Alpha158 configs; B25 Bell et al. 2025 bond paper search grid; GS25 Goyal & Saretto 2025.

| model | hyperparameter | options (source) |
|---|---|---|
| LightGBM | learning rate | 0.2 (Q) |
| | max depth, leaves | 8, 210 (Q) |
| | feature and sample fractions | 0.8879, 0.8789 (Q) |
| | L1, L2 | 205.7, 581.0 (Q) |
| | rounds | 1,000, stop after 50 without gain (Q) |
| XGBoost | trees | 647 (Q) / 10, 50, 100 (B25) |
| | max depth | 8 (Q) / 5 to 9 (B25) |
| | learning rate | 0.0421 (Q) / 0.01, 0.1, 0.3, 0.5 (B25) |
| | sample fraction | 0.8789 (Q) / 0.5, 0.75, 1 (B25) |
| | L2 (lambda) | 1, 2, 4, 8 (B25) |
| Random forest | trees | 100 (B25) |
| | max features | 0.1, 0.25, 0.5, 0.75, 1 (B25) |
| | max depth | 2, 4, 8 (B25) |
| | min samples per leaf, per split | 1, 2, 4; 2, 4, 8 (B25) |
| DoubleEnsemble | sub-models | 3 LightGBM models of 28 rounds each, with sample reweighting and feature selection (Q) |
| IPCA | latent factors | 1 to 5 (GS25 paper) / 1 to 6 (GS25 code) |
| | fitting | tolerance 1e-6, at most 1,000 iterations, expanding window (GS25) |

Open (she has not said): whether LightGBM, XGBoost and random forest on per-time-step data use these values or
KIRBy's vector-based defaults (LightGBM 100 trees; XGBoost 100 trees, colsample 0.5; RF 100 trees, sqrt).

### Per-time-step interval models, hyperparameter options

Model settings come from the per-series sources; window rows from the per-time-step dataset sources.
FI = FI-2010 papers (DeepLOB, TransLOB, LOBCAST Table 1, TLOB); LB LOBench; Q Qlib; M24 MASTER.

| model | hyperparameter | options (source) |
|---|---|---|
| all models | window (last N steps) | FI-2010: 100 events (FI) / 5, 10, 15, 40, 50, 128, 300, 384 events (FI) |
| | | LOBench: 100 snapshots (LB) |
| | | Qlib: 20 days / 60 days (Q) |
| | | MASTER: 8 days / 4 and 16 days (M24) |
| | | Bonds, options: no window in the sources |
| TSF, RISE, STSF, R-STSF, CIF, DrCIF, QUANT | all other rows | as the per-series interval table, with "series" read as "window" |
| STSF, R-STSF | label type | classes only (aeon) |
| TSF, RISE, CIF, DrCIF, QUANT | label type | classes / numbers (aeon classifier and regressor) |

- A window shorter than RISE's redux minimum interval of 16 rules out MASTER's 8 days and FI-2010's 5, 10 and 15 events for that setting.
- QUANT's interval depth is capped at log2(window length) + 1: at most 4 on MASTER's 8-day window.

## Timing measured so far (one outer fold of LSST, 3,940 training samples, CPU, 4 torch threads, 2026-12-02)

Seconds per epoch, networks at the list values: DNN 0.08; MLP 1.34; attention pooling 0.12 (1 head), 0.13
(4 heads); FCN 5.12; ResNet 9.68; Gohr depth 1 0.45, depth 10 3.18; Inception 11.6; InceptionTime 58.8; LITE
3.47; LITETime (5) 17.8; LSTM 8/64/128 cells 0.29/1.07/2.56; GRU 8/64/128 cells 0.64/1.55/3.25; Transformer
width 128 18.6, width 64 8.83.
Seconds per fit, interval models at aeon defaults (200 trees): TSF 107; RISE 26; STSF 1,028; R-STSF 391; CIF
killed at 1,800; DrCIF and QUANT not reached. Other datasets not reached (run stopped).
Source: /Volumes/seagate/grid_s_timing/seconds_both_20261202_191602.jsonl.
