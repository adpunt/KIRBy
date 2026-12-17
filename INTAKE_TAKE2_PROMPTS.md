# Research prompts for the ten datasets with no research output

Rewritten 2026-12-17, replacing the nine prompts of 2026-12-16. One prompt per dataset. Each is
self-contained: a research chat cannot read this repository, so every fact it needs is restated
inside the prompt.

The shape follows her LSST prompt, with five things added that the LSST prompt does not ask for and
that were missing on other datasets when the material was audited: each model's exact settings read
from the code, with file and line; whether each transform is a whole view or a set of features added
beside one; what each transform does with that dataset's own missing values and padding; an audit of
the split and the preprocessing against the authors' own repository; and how much room sits above
the best published score. Nothing asks for timing.

Not written:

- **Daily yfinance prices.** Four things are open and hers to set — which stocks, which years, the
  prediction target, the trading strategy. No prompt can be scoped until they are set, and by her
  own sentence of 2026-12-02 no published score will ever exist for it.
- **RML22.** A research file exists at `~/Downloads/RML22.md`, so it is not in this set. That file
  has no model settings for STF-GCN, MCLDNN, AMC-Net, MCDformer, AvgNet or CCTL-Net, has not read
  the Transactions on Wireless Communications paper, and does not resolve which release the scores
  were measured on. A top-up prompt for those three things is not written yet.

---

## 1. FI-2010

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: FI-2010 limit order book (Ntakaris, Magris, Kanniainen, Gabbouj, Iosifidis 2018,
> Journal of Forecasting 37(8):852-866, doi 10.1002/for.2543, arXiv 1705.03233). 10 trading days,
> 5 Helsinki stocks. One sample = one snapshot, taken every 10 order-book events, 144 features.
> Features 1-40 are ask price, ask volume, bid price and bid volume for levels 1-10; 41-144 are the
> Kercheval-Zhang derived sets. Label = direction of the mid-price move 10, 20, 30, 50 or 100 events
> ahead, 3 classes. Published split "Setup 2" is days 1-7 against days 8-10. Best published macro F1
> on Setup 2: TLOB 81.55 / 82.68 / 90.03 / 92.81 at 10 / 20 / 50 / 100 events (arXiv 2502.15757,
> Table 3). The files ship at decimal precision, which is each raw value divided by a fixed power of
> ten per feature. Nine of the 144 features (1-based 130, 131, 132, 136, 137, 138, 142, 143, 144)
> are 0 everywhere, and 46.4% of the (stock, snapshot) positions in the panel are padding.
>
> WHAT I NEED
>
> 1. Models evaluated on this exact split: name, macro F1 per horizon, paper + table, code link, and
>    each model's exact settings — layers, widths, optimiser, learning rate, batch size, epochs,
>    early stopping, input window — read from the code, with file and line. Cover DeepLOB, TransLOB,
>    TLOB, MLPLOB, BINCTABL, LOBCAST's 15 models, and the tree and linear models in the TLOB and
>    Ntakaris tables. Mark results on other setups or other order-book data separately.
> 2. Transforms that turn an order-book window into features. For each: exact definition, number of
>    features for a 10-level book, source paper, measured effect if any, whether it is a whole model
>    input on its own or a set of features added beside the raw book, and what it does with padded
>    positions and with the nine all-zero features. Cover order-flow imbalance, queue and depth
>    imbalance, the spread and mid-price series, returns and first differences as a stationarity
>    fix, the alternative normalisations (per-sample, decimal precision, z-score from the training
>    days), spectral and wavelet transforms, event-clock against wall-clock resampling, and the
>    40-feature against 144-feature cuts. Add anything else the field uses.
> 3. Any study comparing feature sets with the same model on this data. Numbers.
> 4. An audit of the published pipeline against the authors' own code: how one sample is built, how
>    the label is smoothed, which files are train and test, how the features are scaled and whether
>    the scaling of the test days uses statistics computed from them, and how each paper averages F1.
>    DeepLOB's published F1 is class-size weighted, not macro — its recall equals its accuracy in
>    every row — so say per paper which averaging the score uses. File and line for each.
> 5. How much room sits above the best published score, and any published score for a rule with no
>    fitting. I have measured that the direction of the past k-event move alone scores macro F1
>    79.8 / 68.0 / 80.3 / 83.3 at 10 / 20 / 50 / 100 events, which is 2 to 16 points below the best
>    published models; check that against anything published.
>
> Verify every score at its source and name the table it came from. Write "not checked" beside
> anything you could not open, rather than inferring it.

---

## 2. LOBench

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: LOBench, the A-share limit-order-book representation-learning benchmark (Zhong, Lin,
> Yang, arXiv 2505.02139). 50 assets, 10 trading days. One sample = one 3-second order-book state,
> 40 features, in the order BidPrice10..1, AskPrice1..10, BidVolume10..1, AskVolume1..10. Label =
> price direction 5 states ahead, 3 classes, at a threshold of 0.0003; labels exist only at every
> 8th state from the 100th state of a session. Metric = macro F1. The released data was ALREADY
> scaled by the source, per asset, from days 1-7: one mean and standard deviation over all 20 price
> features together and one over all 20 volume features together. Gaps of at most 30 s were
> forward-filled, and no missing value sits at a position that holds data. No dates exist in the
> files.
>
> I have NO published score for this 50-asset panel. The release README, the code README and the
> config hold none, and arXiv 2505.02139 v1 uses a different protocol (threshold 0.0001, balanced
> classes). The only reference point I have is the constant predictor: always "stationary" gives
> accuracy 0.748 and macro F1 0.285.
>
> WHAT I NEED
>
> 1. Any published score on this panel, from the accepted version of the paper or anywhere else:
>    model, macro F1, paper + table, code link. If none exists, say so plainly — that answer is as
>    useful to me as a table.
> 2. Settings for the benchmark's own baselines: CNN2, LSTM, Transformer, iTransformer, TimesNet,
>    TimeMixer, SimLOB, TLOB. I have only "latent 256, Adam, 100 epochs". Read the authors' code and
>    give each model's layers, widths, learning rate, batch size, epochs, early-stopping rule and
>    input window, with file and line.
> 3. Transforms that turn an order-book window into features. For each: exact definition, number of
>    features for a 10-level book, source paper, measured effect if any, whether it is a whole model
>    input on its own or a set of features added beside the raw book, and what it does with the
>    forward-filled positions. Cover order-flow imbalance, queue and depth imbalance, the spread and
>    mid-price series, returns and first differences, the alternative normalisations, spectral and
>    wavelet transforms, and resampling by event against by clock. Add anything else the field uses.
> 4. Any study comparing feature sets with the same model on this data or on comparable A-share
>    order-book data. Numbers.
> 5. An audit against the authors' code: how one sample is built, why labels sit at every 8th state,
>    which days are train and test, and exactly which days the released scaling statistics were
>    fitted on. File and line for each. This last one matters to me: if the statistics were fitted
>    on days 1-7, then any evaluation that tests on day 6 or 7 is testing inside them.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.

---

## 3. Qlib CSI300 Alpha158

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: Qlib's CSI300 Alpha158 benchmark (Yang, Liu, Zhou, Bian, arXiv 2009.11189;
> github.com/microsoft/qlib, examples/benchmarks). One sample = one stock on one trading day, 158
> features built from rolling windows of 5, 10, 20, 30 and 60 days. Label = `Ref($close,-2) /
> Ref($close,-1) - 1`, the return two days ahead. Metric = the mean over days of the Spearman
> correlation across stocks (Rank IC). Published test period 2017-01-01 to 2020-08-01, 20 runs per
> model. Best published Rank IC: TRA 0.0540; LightGBM 0.0469, XGBoost 0.0505, DoubleEnsemble 0.0502,
> Linear 0.0472, MLP 0.0429, LSTM 0.0435, GRU 0.0428, Transformer 0.0407. One feature, VWAP0, is
> missing in 100% of samples; ROC10, ROC20, ROC30 and ROC60 miss 2.1% to 3.3% and every other
> feature misses under 2%.
>
> WHAT I NEED
>
> 1. Models evaluated on this exact benchmark: name, IC and Rank IC, the leaderboard entry or paper
>    and table, code link, and each model's exact settings read from the code or its yaml, with file
>    and line. Qlib's own table omits TFT and SFM settings — get those too. Mark results on Alpha360
>    or on another universe separately.
> 2. Transforms that turn a daily stock panel into features. For each: exact definition, number of
>    features, source paper, measured effect if any, whether it is a whole model input on its own or
>    a set of features added beside Alpha158, and what it does with the missing values named above.
>    Cover Alpha360 and the other published alpha libraries, the division of Alpha158 into its
>    feature groups, cross-sectional rank against z-score against industry-neutralisation as
>    different inputs of the same features, and calendar or macroeconomic augmentations. Add anything
>    else the field uses.
> 3. Any study running one model on Alpha158 and on Alpha360 and reporting both scores, or comparing
>    feature sets with the same model on this data in any other way. Numbers. This is the comparison
>    that tells me what the input representation is worth here.
> 4. An audit against Qlib's own code: how the 158 features are computed, how the label is built,
>    which dates are train, validation and test, and the preprocessing each model family gets — the
>    tree configurations appear to pass missing values straight through while the network
>    configurations subtract a training median, divide by 1.4826 times the training median absolute
>    deviation and clip to [-3, 3]. Also whether the training labels are transformed per day, and by
>    which processor for which model. File and line for each.
> 5. How much room sits above the best published Rank IC, and any published score for a rule with no
>    fitting on this benchmark.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.

---

## 4. MASTER, CSI300 and CSI800

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: MASTER's released stock panels (Li, Li, Zhu, Qiu, Yang, AAAI 2024,
> doi 10.1609/aaai.v38i1.27767, arXiv 2312.15235, github.com/SJTU-DMTai/MASTER), both the CSI300 and
> the CSI800 universe. One sample = one stock on one trading day, an 8-day window of 221 features,
> which are Alpha158's 158 stock features plus 63 market features that are equal for every stock of
> a day. Label = `Ref($close,-5) / Ref($close,-1) - 1`. Metric = information coefficient, the daily
> correlation across stocks.
>
> A thing that shapes every answer: the paper's Table 1 was measured on company data the authors can
> no longer reach, so the released files were rebuilt from github.com/chenditc/investment_data and
> Table 1 is NOT a comparison for them. Scores I have on the released files: MASTER 0.0592 on CSI300
> (repository `model/performance.xlsx`, 5 seeds), 0.0480 on CSI800; MASTER 0.058 and 0.047 over
> 5 and 10 seeds (Guo 2026, arXiv 2609.08106). The released files are already scaled by the source:
> median and median absolute deviation over 2008-01-01 to 2020-03-31, clipped to [-3, 3], missing
> values set to 0, and the statistics are not shipped.
>
> WHAT I NEED
>
> 1. Models evaluated on the RELEASED files, for both universes: name, IC and rank IC, paper or
>    repository and table, code link, and each model's exact settings read from the code, with file
>    and line. StockMamba (Mathematics 2026, doi 10.3390/math14111859) reports CSI800 IC of XGBoost
>    0.044, LightGBM 0.047, LSTM 0.035, GRU 0.040, Transformer 0.042, HIST 0.048, DTML 0.045, MASTER
>    0.052, StockMamba 0.059 — I read those from a summary, not the PDF. Confirm each from the PDF's
>    own table, say whether the data is MASTER's released files or something else from the Qlib
>    platform, and give each baseline's settings. Keep scores on the unreachable company data in a
>    separate table.
> 2. Transforms that turn a daily stock panel into features. For each: exact definition, number of
>    features, source paper, measured effect if any, whether it is a whole model input on its own or
>    a set of features added beside the 221, and what it does with the zeros the source's own fill
>    leaves behind. Cover Alpha360 and the other published alpha libraries, the 158 stock features
>    against the 63 market features as two separate inputs, cross-sectional rank against z-score
>    against industry-neutralisation, and calendar or macroeconomic augmentations.
> 3. Any study comparing feature sets with the same model on this panel. Numbers.
> 4. An audit against the authors' code: how one sample is built, how the label is built at each
>    horizon, which dates are train, validation and test for each universe, and whether the training
>    labels are trimmed and z-scored per day. A user reports in issue 27 that the CSI800 training
>    file holds about 200 stocks per day before 2012 — check that at source. File and line for each.
> 5. Any published IC for the 2, 7 and 10-day return horizons. I have none; the supplement appears
>    to show returns only, in a figure. Also how much room sits above 0.0592 on CSI300 and 0.0480 on
>    CSI800, and any published score for a rule with no fitting.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.

---

## 5. Corporate bonds

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: the corporate bond return panel of Bell, Kakhbod, Lettau and Nazemi (NBER w33320;
> Journal of Financial Economics 181 (2026) 104294, doi 10.1016/j.jfineco.2026.104294; data at
> Mendeley doi 10.17632/nsv3w5svp7.2). 1,207 bonds x 218 months, 2002-07 to 2020-08. One sample =
> one bond in one month, 81 features, which are the authors' own selection. Label = next month's
> winsorised excess return. Metric = uncentred R squared pooled over bond-months, `1 - sum((y -
> yhat)^2) / sum(y^2)`, which is not sklearn's r2. Split: train to 2010-06, validate to 2011-06,
> test 2011-07 to 2020-08. Published test values, NBER w33320 Table 2: random forest 13.34%,
> explainable boosting 12.10%, XGBoost 11.97%, LASSO 7.99%, OLS -2.34%. 5.41% of the feature values
> are missing, 24 features miss between 15.4% and 24.1%, and the 40 market-level features miss none.
>
> WHAT I NEED
>
> 1. Models evaluated on this exact panel and split: name, uncentred R squared, paper + table, code
>    link, and each model's exact settings. The paper publishes search grids; I need the values the
>    authors CHOSE, read from their code, with file and line. No network is published as far as I
>    know — check that. Mark results on other bond panels separately.
> 2. Transforms that turn a monthly characteristic panel into features. For each: exact definition,
>    number of features, source paper, measured effect if any, whether it is a whole model input on
>    its own or a set of features added beside the 81, and what it does with the missing values named
>    above. Cover the division of the predictors into their economic groups as separate inputs,
>    cross-sectional rank against z-score against raw levels, the interactions and basis expansions
>    the machine-learning asset-pricing papers use, lagged values of the predictors, and
>    macroeconomic series used alongside. Add anything else the field uses.
> 3. The predictor-group ablation. The authors say that dropping one predictor group takes the score
>    from 13% to 6-7%. Give the full ablation table, which group that is, and where it came from.
>    Also any other study comparing feature sets with the same model on bond returns. Numbers.
> 4. An audit against the authors' code: how one sample is built, how the label is winsorised, how
>    the features are scaled, and the two different fills the model families get — the trees appear
>    to receive scaled values with missing values still in them while the linear models receive the
>    month's median and then 0. Also note that the authors train weighted by each bond's market-value
>    share and test unweighted. The paper names two look-ahead sources: say what they are, with file
>    and line.
> 5. How much room sits above 13.34%, and any published score for a rule with no fitting. A
>    historical-mean rule has been computed at 0.73% but not published; check that against anything
>    published.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.

---

## 6. Goyal-Saretto option panel

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: the option return panel of Goyal and Saretto (Review of Financial Studies 38(6):1783-1821,
> doi 10.1093/rfs/hhae087; data at Harvard Dataverse doi 10.7910/DVN/4LD1N0). 7,862 stocks x 323
> months. One sample = one stock in one month, 46 features. Ten different definitions of the option
> return are the labels, held as ten separate tasks. Metric = uncentred R squared, `1 - sum(err^2) /
> sum(R^2)`. The source applies one preprocessing step to every model: within each month, each
> feature's finite values are ranked over all stocks with a value that month, the ranks are mapped to
> a normal score, and what is still missing is set to 0. 14.9% of the feature values among labelled
> samples are missing; MFvol and the five features built from it miss 79%.
>
> A thing that shapes every answer: NO FORECAST SCORE IS PUBLISHED for this panel, for any task. The
> published IPCA R squared (6.70 / 8.74 / 9.32 / 9.77 / 10.26% at 1 to 5 factors, Table 2 panel B)
> uses the factor return of the test month itself, so it is not a forecast. Predicting each task's
> overall mean has been measured at 0.3% to 2.7% uncentred R squared, unpublished.
>
> WHAT I NEED
>
> 1. Any published out-of-sample FORECAST score on this panel, or on a comparable monthly option
>    panel, from a tree, a network or a linear model: name, score, paper + table, code link, and the
>    model's exact settings read from the code, with file and line. Check Bali, Beckmeyer, Moerke and
>    Weigert (Review of Financial Studies 2023) among others — I have their result only second-hand
>    as "more than 2.5%". If no forecast score exists on this panel, say so plainly.
> 2. Transforms that turn a monthly option-and-stock characteristic panel into features. For each:
>    exact definition, number of features, source paper, measured effect if any, whether it is a
>    whole model input on its own or a set of features added beside the 46, and what it does with the
>    missing values named above, especially the 79% missing MFvol group. Cover the division of the
>    characteristics into their groups as separate inputs, the rank-to-normal-score transform against
>    z-score against raw levels, interactions and basis expansions, lagged values, and the implied-
>    volatility surface features the options literature uses.
> 3. Any study comparing feature sets with the same model on option returns. Numbers.
> 4. An audit against the authors' MATLAB code: how one sample is built, how each of the ten return
>    definitions is computed and over which window, which months are train and test and how often the
>    model is refitted, and exactly how the rank-to-normal-score transform treats a stock with no
>    value that month. File and line for each.
> 5. Whether the published IPCA numbers can be compared with a forecast at all, said in your own
>    words after reading the code, and how much room sits above a mean-predicting rule.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.

---

## 7. VOLARE

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: VOLARE, a realised-volatility dataset and benchmark covering stocks, currencies and
> futures, used in Brini et al. (arXiv 2607.05291v2, code at github.com/Alessiobrini/tsfm-rv) and in
> Kilic (Federal Reserve FEDS 2025-061r1). One sample = one series on one day. The dataset ships
> realised variance, bipower variation, signed semivariances and realised quarticity per series.
> Metric = QLIKE. Brini compares Log-HAR, HAR, HAR-J, HAR-RS, HARQ, ARFIMA, ARMA, MEM, XGBoost on
> three HAR features, a feed-forward network, an LSTM, TTM and TimesFM-2.5. Kilic compares HAR,
> THAR, STHAR, MSHAR, ARFIMA-X, XGBoost, a feed-forward network, an LSTM and attention variants.
> Brini's best model beats Log-HAR by 0.004 QLIKE at one day ahead, 0.190 against 0.194.
>
> WHAT I NEED
>
> 1. Models evaluated on this data: name, QLIKE and any other loss reported, paper + table, code
>    link, and each model's exact settings read from the code, with file and line. Specifically, read
>    `run_ml_volare.py` in github.com/Alessiobrini/tsfm-rv for the XGBoost, feed-forward and LSTM
>    settings, and give the TTM and TimesFM-2.5 fine-tuning settings. Kilic ships no code, so give
>    whatever the paper and its online appendix state, and report Kilic's per-stock loss levels,
>    because the main text gives only the share of series each model wins on.
> 2. Transforms that turn a realised-volatility series into features. For each: exact definition,
>    number of features, source paper, measured effect if any, whether it is a whole model input on
>    its own or a set of features added beside, and what it does with missing days and with series
>    that start late. Cover the HAR term structure (daily, weekly, monthly averages) and its longer
>    variants, the jump and signed-semivariance decompositions, the realised-quarticity correction
>    HARQ uses, logs against levels, and the generic time-series feature sets such as catch22 and
>    tsfresh applied to the volatility series. Add anything else the field uses.
> 3. Any study comparing feature sets with the same model on realised volatility. Numbers.
> 4. An audit against the authors' code: how the series are built, how train and test days are
>    separated and how often the model is refitted, and the two problems I have a note of — a
>    winsorisation change between v1 and v2 of the paper, and two look-ahead items in the
>    repository. Say what each is, with file and line.
> 5. How much room sits above Log-HAR. No last-value baseline is published: find one, or state that
>    none exists. With a margin of 0.004 QLIKE I need to know what a no-model rule scores.
>
> Also: downloading VOLARE needs an account requested through a Google Form, so I have never seen
> the files. Give the exact column list, file format, file size and series coverage from the paper
> or the documentation, and check whether nine of the paper's 40 tickers are missing from today's
> free tier.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.

---

## 8. DroneRF

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, plus an audit of how the data is put together.
>
> DATASET: DroneRF (data at Mendeley doi 10.17632/f4c2b4n755.1; code at github.com/Al-Sad/DroneRF;
> papers Al-Sa'd et al., Future Generation Computer Systems 100:86-97, 2019,
> doi 10.1016/j.future.2019.05.007, and Allahham et al., Data in Brief 26:104313, 2019,
> doi 10.1016/j.dib.2019.104313). 2.4 GHz recordings of drones, captured in two 40 MHz halves by two
> receivers at once. The published pipeline cuts each recording into chunks of 100,000 samples, takes
> a 2,048-point FFT per chunk and per band, keeps the upper 1,024 bins, scales the high band to
> continue the low band, stacks and squares, then divides each class by its own maximum over all its
> chunks. Three tasks on the same 22,700 chunks: drone present or not (2 classes), drone type
> (4 classes), drone and flight mode (10 classes). Published classifier: three hidden layers of 128
> ReLU units, sigmoid output, mean squared error, Adam, 200 epochs, batch 10. Published split:
> `StratifiedKFold(n_splits=10, shuffle=True, random_state=1)` over chunks. Published accuracy: 99.7,
> 84.5 and 46.8.
>
> WHAT I NEED
>
> 1. Models evaluated on this dataset: name, accuracy per task, paper + table, code link, and each
>    model's exact settings read from the code, with file and line. Swinney and Woods (Aerospace
>    8(3):79, 2021, doi 10.3390/aerospace8030079) pass power-spectral-density, spectrogram, amplitude
>    histogram and I/Q constellation images through an ImageNet ResNet50 with logistic regression on
>    the features and report "over 91%" on the 10 classes — their full text refuses automated
>    download, so I have no image size, window, overlap, normalisation or training settings, and I do
>    not know whether their 5 folds are by chunk or by recording. Get those. Also get Shulman's
>    split — whether it groups segments by flight or shuffles freely — and the support-vector-machine
>    grid of Kılıç, including its step.
> 2. Transforms that turn a 2.4 GHz recording segment into features. For each: exact definition,
>    number of features, source paper, measured effect if any, whether it is a whole model input on
>    its own or a set of features added beside the 2,048-bin spectrum, and how it treats a recording
>    shorter than one chunk. Cover spectral estimates, time-frequency images, amplitude and phase
>    statistics, higher-order cumulants, wavelet transforms and constellation images. Add anything
>    else the radio literature uses.
> 3. Any study feeding one model several different input representations of drone radio recordings
>    and reporting each score. Numbers. I have my own measurements of this and want an external
>    comparison beside them.
> 4. An audit of the published pipeline against the authors' code. Two things I have already found,
>    which I want checked and placed: MATLAB's `fft(x, 2048)` truncates the 100,000-sample chunk to
>    its first 2,048 samples, so 97,952 of every chunk's samples are unused; and the per-class
>    division by that class's maximum is computed over all chunks, test chunks included. Say whether
>    any published result avoids either. Also: chunks of one recording fall in both the training and
>    the test fold under the published split, so say which papers, if any, split by recording.
> 5. How much room sits above 46.8% on the 10-class task, which is the only one of the three not
>    close to saturated, and any published score for a rule with no fitting.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.

---

## 9. Matbench

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it.
>
> DATASET: Matbench v0.1, the six regression tasks (Dunn, Wang, Ganose, Dopp, Jain, npj
> Computational Materials 6, 138, 2020; leaderboard at github.com/materialsproject/matbench). One
> sample = one inorganic compound; the target is one number. Metric = mean absolute error in the
> target's own unit. Split = Matbench's own five test folds,
> `KFold(5, shuffle=True, random_state=18012019)`. The tasks are jdft2d (636 compounds, exfoliation
> energy in meV/atom), phonons (1,265, last phonon DOS peak in cm^-1), expt_gap (4,604, measured band
> gap in eV, composition only), dielectric (4,764, refractive index), log_gvrh (10,987, log10 shear
> modulus) and perovskites (18,928, formation energy in eV per unit cell).
>
> I already have the two leaderboard entries at implementation detail: the random forest
> ("RF-SCM/Magpie") and MODNet v0.1.12, with per-fold mean absolute errors for both. What I am
> missing is everything beside them.
>
> WHAT I NEED
>
> 1. Every model that has been run on these six regression tasks beyond those two: name, mean
>    absolute error per task and per fold where reported, the leaderboard entry or paper and table,
>    code link, and the model's exact settings read from the code — architecture, featuriser, feature
>    selection, optimiser, learning rate, batch size, epochs — with file and line. Cover at least
>    ALIGNN, coGN, CrabNet, MODNet's later genetic version and Automatminer. Mark any result not run
>    under Matbench's own five folds separately, and say which fold definition it used.
> 2. For each of those models, whether its input is a fixed-length feature vector, a crystal graph or
>    a structure object. My method fits models on a table of features, so a graph network is a
>    comparison point rather than something I can run.
> 3. Transforms that turn a crystal structure or a chemical composition into a fixed-length feature
>    vector. For each: exact definition, number of features, source paper, measured effect if any,
>    whether it is a whole model input on its own or a set of features added beside, and what it does
>    for the composition-only task, which has no structure. Cover the Magpie and other composition
>    descriptors, the site and structure featurisers of matminer, orbital-field matrices, sine
>    Coulomb matrices, radial and angular distribution functions, and learned composition embeddings.
> 4. Any study comparing feature sets with the same model on these tasks. Numbers.
> 5. How much room sits above MODNet v0.1.12 on each of the six tasks, and the leaderboard's own
>    current best per task with its entry name.
>
> Verify every score at its source and name the leaderboard entry or table. Write "not checked"
> beside anything you could not open.

---

## 10. ProteinGym

> I am building feature sets ("views") for a benchmark and need a sourced list of models and
> transforms for it, under a constraint that rules out the obvious transforms.
>
> DATASET: ProteinGym v1.3, the substitution benchmark, supervised setting (Notin et al., NeurIPS
> 2023; github.com/OATML-Markslab/ProteinGym). 217 assays, each a separate task. One sample = one
> variant of one protein, a full-length copy with one residue substituted, and a measured fitness
> score. Metric = Spearman. Each assay ships three fold assignments; I use `fold_modulo_5` and
> `fold_contiguous_5`, both of which assign POSITIONS to folds, so a held-out position is never
> mutated in training. Published supervised baselines put a 1-D convolution and mean pooling on a
> protein language model's embeddings plus a learned scalar for a zero-shot score, trained 10,000
> steps at batch 64. Published Spearman under modulo folds runs about 0.17 to 0.73 for ESM-1v, 0.28
> to 0.79 for MSA Transformer and 0.23 to 0.83 for ProteinNPT across the assays I have chosen.
>
> THE CONSTRAINT: because folds split by position, a one-hot encoding or a BLOSUM score at a position
> carries no signal — I have measured that both collapse to one identical pattern across the held-out
> samples and Spearman comes back undefined, and the benchmark's own One-Hot Encodings scores agree,
> running from -0.076 to 0.179. So every transform you give me has to carry signal when the mutated
> position is unseen in training.
>
> WHAT I NEED
>
> 1. Transforms of a protein variant into a fixed-length feature vector that survive position-
>    disjoint folds. For each: exact definition, number of features, source paper, measured effect if
>    any, whether it is a whole model input on its own or a set of features added beside, and what it
>    does for a protein with no multiple sequence alignment and no solved structure. Cover pooled
>    language-model embeddings and the pooling choices, amino-acid composition, physicochemical
>    descriptors of the substitution, structural and solvent-accessibility features, conservation
>    statistics, and whatever else the field uses.
> 2. Any published result that fits an ordinary model on fixed-length features of ProteinGym
>    variants — gradient boosting, random forest, support vector machine, ridge — with its Spearman,
>    the fold scheme it used, and the paper and table. The published baselines' convolutional head
>    cannot be matched by a model fitted on a feature vector, so their Spearman values are not a
>    comparison for me. If no such result exists, say so plainly.
> 3. Any study comparing feature sets with the same model on deep mutational scanning data, under
>    position-disjoint folds or under random folds, saying which. Numbers.
> 4. An audit against ProteinNPT's code: how each baseline's input is built, exactly how the three
>    fold assignments are computed, and how the zero-shot scalar enters the model. I want to know
>    whether adding a zero-shot score to my own features would be stacking a published predictor
>    rather than building a view. File and line for each.
> 5. Which embedding models need an access request for their weights, Tranception in particular, and
>    what the request involves.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you could
> not open.
