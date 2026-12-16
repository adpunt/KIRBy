# Research prompts for the datasets whose background material is short

Written 2026-12-16. One prompt per block. Each prompt is self-contained: a research chat has no
access to this repository, so every fact it needs is restated inside the prompt.

The output shape every prompt asks for is the shape of the seven files that already exist
(`~/Downloads/LSST.md`, `BEANS.md`, `UCRCrop.md`, `RoBo6.md`, `speck.md`, `RML22.md`, `WiSig.md`):
a published-results table whose rows are models and whose columns carry the score, the paper and
table it was read from, and the code that produces it; a catalogue of input representations with
each one's definition, its feature count, its implementation details and its source; a split audit
against the authors' own repository; and a table of the same model fed different inputs.

Not written: a prompt for daily yfinance prices. No published score exists for it by design, and
the stocks, the years, the prediction target and the trading strategy are all hers to set. A
research session cannot start until those four are set.

---

## Prompt 1 — Order-book input representations (FI-2010 and LOBench)

> I am building a feature-selection method that takes several different input representations of
> the same samples, scores every feature in every representation, and picks a fixed budget of
> features across them. I need a catalogue of input representations for limit-order-book data, and
> the published model settings I am missing, for two benchmarks.
>
> **FI-2010** (Ntakaris et al. 2018, Journal of Forecasting 37(8):852-866, doi 10.1002/for.2543,
> arXiv 1705.03233). Ten trading days, five Helsinki stocks, 144 features per snapshot, one
> snapshot every ten order-book events. Features 1 to 40 are ask price, ask volume, bid price and
> bid volume for levels 1 to 10; features 41 to 144 are the Kercheval-Zhang derived sets. The label
> is the direction of the mid-price move 10, 20, 30, 50 or 100 events ahead, in three classes. The
> files ship at decimal precision, which is each raw value divided by a fixed power of ten per
> feature.
>
> **LOBench** (the limit-order-book representation-learning benchmark, 50 Chinese assets, 40
> features per 3-second state, label the price direction 5 states ahead).
>
> Four things, in this order.
>
> 1. **Input representations.** Every way the literature turns an order-book window into model
>    input, each with: what is computed, in a formula or in words precise enough to implement; how
>    many features it produces per time step for a 10-level book; which paper or repository it comes
>    from, with a link; and any published number showing how much it changed a score. Cover at
>    least order-flow imbalance, queue and depth imbalance, the spread and mid-price series,
>    returns and first differences as a stationarity fix, the alternative normalisations (per-sample,
>    decimal precision, z-score from training days, per-asset statistics), spectral and wavelet
>    transforms of the book, and event-clock against wall-clock resampling. Add anything else the
>    field uses that I have not named. Say for each whether it is a whole model input on its own or
>    a set of features added beside the raw book.
> 2. **Settings I am missing for LOBench's baselines.** CNN2, LSTM, Transformer, iTransformer,
>    TimesNet, TimeMixer and SimLOB. I have only "latent 256, Adam, 100 epochs". Read the authors'
>    code and give each model's layers, widths, learning rate, batch size, epochs and early-stopping
>    rule, with the file and line.
> 3. **A published score table for LOBench.** I have none. If the accepted version of the paper
>    publishes per-asset or panel scores, give them with the table they came from. If no score is
>    published for the 50-asset panel, say so plainly.
> 4. **FI-2010's F1 averaging.** DeepLOB's published F1 is class-size weighted, not macro: its
>    recall equals its accuracy in every row. Open the code of DeepLOB (arXiv 1808.03668), LOBCAST
>    and TLOB (arXiv 2502.15757) and say, per paper, exactly how F1 is averaged and exactly how the
>    label is smoothed, with the file and line. I need to know which published numbers can be
>    compared with a macro F1.
>
> Verify every score at its source and give the table it came from. Where you cannot open a source,
> write "not checked" beside the claim rather than inferring it.

---

## Prompt 2 — Input representations for daily stock panels (Qlib CSI300 Alpha158, MASTER CSI300 and CSI800)

> I am building a feature-selection method that takes several different input representations of
> the same samples, scores every feature in every representation, and picks a fixed budget of
> features across them. I need a catalogue of input representations for daily Chinese A-share
> panels, and some published settings and scores I am missing.
>
> **Qlib CSI300 Alpha158** (Microsoft Qlib, `examples/benchmarks`). One sample is one stock on one
> day, 158 features built from rolling windows of 5, 10, 20, 30 and 60 days. The label is
> `Ref($close,-2)/Ref($close,-1)-1`, the return two days ahead. The metric is information
> coefficient and rank information coefficient, computed per day and averaged.
>
> **MASTER** (Li et al. 2024, github.com/SJTU-DMTai/MASTER). One sample is one stock on one day,
> an 8-day window of 221 features, which is Alpha158's 158 stock features plus 63 market features.
> The label is `Ref($close,-5)/Ref($close,-1)-1`. The repository ships CSI300 and CSI800 files
> rebuilt from github.com/chenditc/investment_data, because the paper's own company data is no
> longer reachable, so the paper's Table 1 is not a comparison for the shipped files.
>
> Three things.
>
> 1. **Input representations.** Every alternative input the field builds from a daily stock panel,
>    each with its definition, its feature count, implementation detail precise enough to build it,
>    its source with a link, and any published number showing its effect. Cover at least Alpha360
>    and the other published alpha libraries, the division of Alpha158 into feature groups, the 158
>    stock features against the 63 market features as two separate inputs, cross-sectional rank
>    against z-score against industry-neutralisation as three different inputs of the same features,
>    and calendar or macroeconomic augmentations. Add whatever else the field uses. For each, say
>    whether it is a whole model input or a set of features added beside Alpha158.
> 2. **Alpha158 against Alpha360, same model.** Any published table that runs one model on both and
>    reports both scores. This is the comparison that tells me how much the input representation is
>    worth on this data.
> 3. **Settings and scores for the CSI800 baselines.** StockMamba (Mathematics 2026, doi
>    10.3390/math14111859) reports CSI800 information coefficients of XGBoost 0.044, LightGBM 0.047,
>    LSTM 0.035, GRU 0.040, Transformer 0.042, HIST 0.048, DTML 0.045, MASTER 0.052 and StockMamba
>    0.059. I read those from a summary, not the PDF. Confirm each from the PDF's own table, say
>    whether the data is MASTER's shipped files or something else from the Qlib platform, and give
>    each baseline's own settings: layers, widths, learning rate, batch size, epochs. Also report
>    any score on CSI300 or CSI800 from a rule with no fitting, so I know what the floor is.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you
> cannot open.

---

## Prompt 3 — Input representations for characteristic panels (corporate bonds and the Goyal-Saretto option panel)

> I am building a feature-selection method that takes several different input representations of
> the same samples, scores every feature in every representation, and picks a fixed budget of
> features across them. I need a catalogue of input representations for two monthly asset-pricing
> panels, and a published comparison score I am missing.
>
> **Corporate bond returns** (Bell, Kakhbod, Lettau, Nazemi; Mendeley Data doi
> 10.17632/nsv3w5svp7.2). 106,265 firm-months, 81 predictors, date split 35,517 / 5,712 / 65,036.
> Published out-of-sample R2: random forest 13.34%, explainable boosting 12.10%, XGBoost 11.97%,
> LASSO 7.99%, OLS -2.34%. The authors say that dropping one predictor group takes the score down
> to 6-7%.
>
> **Goyal-Saretto option panel.** Monthly option returns, 46 features per stock-month, ten
> different definitions of the return. The source ranks each feature across stocks within a month
> and maps the rank to a normal score, setting missing values to zero. The published model is IPCA
> with 1 to 6 latent factors.
>
> Four things.
>
> 1. **Input representations.** Every alternative input the asset-pricing literature builds from a
>    characteristic panel, each with its definition, feature count, implementation detail and source
>    with a link. Cover at least the division of the predictors into their economic groups as
>    separate inputs, cross-sectional rank against z-score against raw levels, the interactions and
>    basis expansions that the machine-learning asset-pricing papers use, lagged values of the
>    predictors, and any macroeconomic series used alongside. Say for each whether it is a whole
>    model input or features added beside the raw panel.
> 2. **The predictor-group ablation for the bond paper.** The 6-7% figure above. Give the full
>    ablation table, which group was dropped, and the table it came from.
> 3. **The bond paper's chosen hyperparameters.** I have the authors' search grids but not the
>    values they chose. Open their code and give the chosen values per model, with the file.
> 4. **A published forecast score for the option panel.** I have none. IPCA's published R2 uses the
>    test month's own factor return, so it is not a forecast. Find any published out-of-sample
>    forecast score on this panel, or on a comparable monthly option panel, from a tree or a
>    network, with the paper and table. Check Bali et al. 2023 among others. If no such score
>    exists, say so plainly.
>
> Verify every score at its source. Write "not checked" beside anything you cannot open.

---

## Prompt 4 — VOLARE

> I need the background material for a realised-volatility benchmark, for a feature-selection
> method that takes several different input representations of the same samples and picks a fixed
> budget of features across them.
>
> **VOLARE** is a realised-volatility dataset and benchmark covering stocks, currencies and
> futures, used in Brini et al. (arXiv 2607.05291v2) and in Kilic (Federal Reserve FEDS 2025-061r1).
> Brini compares Log-HAR, HAR, HAR-J, HAR-RS, HARQ, ARFIMA, ARMA, MEM, XGBoost on three HAR
> features, a feed-forward network, an LSTM, TTM and TimesFM-2.5, reporting QLIKE. Kilic compares
> HAR, THAR, STHAR, MSHAR, ARFIMA-X, XGBoost, a feed-forward network, an LSTM and attention
> variants. The dataset ships realised variance, bipower variation, signed semivariances and
> realised quarticity per series.
>
> Four things.
>
> 1. **Settings.** Open github.com/Alessiobrini/tsfm-rv and give the exact settings of
>    `run_ml_volare.py`'s XGBoost, feed-forward network and LSTM — trees, depth, learning rate,
>    layers, widths, batch size, epochs, early stopping — with file and line. Do the same for the
>    TTM and TimesFM-2.5 fine-tuning. Kilic ships no code, so for those models give whatever the
>    paper and its online appendix state.
> 2. **Input representations.** Every way the volatility-forecasting literature turns a realised
>    volatility series into model input, each with its definition, feature count, implementation
>    detail and source. Cover at least the HAR term structure (daily, weekly, monthly averages) and
>    its longer variants, the jump and signed-semivariance decompositions, the realised-quarticity
>    correction HARQ uses, logs against levels, and the generic time-series feature sets (catch22,
>    tsfresh) applied to the volatility series. Say which are whole model inputs and which are
>    features added beside.
> 3. **A floor.** No last-value baseline is published. Find any published score for a no-model rule
>    on this data, in QLIKE, or state that none exists. Brini's best model beats Log-HAR by 0.004
>    QLIKE at one day ahead, 0.190 against 0.194, so I need to know how much of that margin is real.
> 4. **The files.** Downloading VOLARE needs an account requested through a Google Form. Tell me
>    the exact column list, the file format, the file size and the series coverage, from the paper
>    or the documentation, so I can decide whether to request access. Nine of the paper's 40 tickers
>    appear to be missing from today's free tier: check that.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you
> cannot open. Also report, for Kilic, the per-stock loss levels, because the main text gives only
> the share of stocks each model wins on.

---

## Prompt 5 — RML22

> I need the full background material for a radio modulation-classification benchmark, for a
> feature-selection method that takes several different input representations of the same samples
> and picks a fixed budget of features across them.
>
> **RML22** is the 2022 rebuild of the RadioML synthetic modulation dataset (Sathyanarayanan,
> Kumar et al., IEEE Transactions on Wireless Communications; repository at
> github.com/upb-lea/RML22 or the authors' own link). One sample is a 2 x 128 complex baseband
> frame, labelled with its modulation class, recorded across a range of signal-to-noise ratios.
>
> Five things.
>
> 1. **Which release.** Different sources describe 420,000, 462,000 and 1,260,000 frames. Establish
>    which releases exist, what each contains, which one each published score was measured on, and
>    which one the download link serves today.
> 2. **The paper's own numbers.** The Transactions on Wireless Communications paper is paywalled and
>    I have not read it. Give its train/test split, its baselines and its accuracy against
>    signal-to-noise ratio, from the paper's own tables.
> 3. **Models.** One table, one row per published model on RML22, giving its accuracy, the
>    signal-to-noise ratio or range it is reported at, the paper and table, and the code that
>    produces it. I have scores but no settings for STF-GCN, MCLDNN, AMC-Net, MCDformer, AvgNet and
>    CCTL-Net. For each, read the code and give layers, widths, optimiser, learning rate, batch size,
>    epochs and early stopping, with file and line. Where no code exists, say so.
> 4. **Input representations.** Every way the modulation-classification literature turns a 2 x 128
>    I/Q frame into model input, each with its definition, feature count, implementation detail and
>    source. Cover at least amplitude and phase, the instantaneous-feature sets, higher-order
>    cumulants (give the exact formulas; the ones I have are unverified), cyclic spectral features,
>    time-frequency images, constellation images, and the wavelet and spectral transforms. Say which
>    are whole model inputs and which are features added beside the raw frame.
> 5. **Same model, different input.** Any published table that feeds one model several of the
>    representations above and reports each score.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you
> cannot open.

---

## Prompt 6 — WiSig, the settings and view sources I am missing

> I have a benchmark's protocols and published scores already. I need the model settings behind the
> newer scores, and sources for a set of transform settings I currently have no justification for.
>
> **WiSig** (Hanna, Karunaratne, Cabric, IEEE Internet of Things Journal 2022; data at cores.ee
> and github.com/ANDROComputationalSolutions/WiSig). WiFi transmitter identification from raw I/Q
> preambles, with author-defined same-day, cross-receiver, cross-day and transmitter-scaling
> protocols. The authors' own network has 39,697 parameters.
>
> Three things.
>
> 1. **Settings for the post-2022 models.** I have scores for a Hamiltonian Transformer (arXiv
>    2605.30364), DRIFT (arXiv 2510.09405), CSCNet and an MTL-SEI method, but no settings. For each,
>    read the paper and its code and give the architecture, optimiser, learning rate, batch size,
>    epochs, early stopping and which WiSig protocol the score is on, with file and line. Where no
>    code is released, say so.
> 2. **Sources for transform settings.** For radio-fingerprinting input representations, give the
>    settings the literature actually uses, with a citation each: the short-time Fourier transform
>    window and hop, the differential constellation trace figure's lag and range, and the Welch
>    segment length. I have values but no source for any of them.
> 3. **Same model, different input.** Any published table that feeds one model several different
>    input representations of WiSig preambles, or of comparable WiFi preamble data, and reports each
>    score.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you
> cannot open.

---

## Prompt 7 — DroneRF, the source settings I could not verify

> I have a benchmark's preprocessing, splits, published scores and a catalogue of input
> representations already. Four specific things are unverified and I need them read at source.
>
> **DroneRF** (Allahham, Al-Sa'd et al., Future Generation Computer Systems 2019 and Data in Brief
> 2019). 2.4 GHz radio recordings of drones, three prediction tasks with 2, 4 and 10 classes. The
> published pipeline is a MATLAB script producing a 2,048-bin spectrum per segment, and the
> published scores are 99.7%, 84.5% and 46.8% accuracy under a stratified 10-fold split with
> shuffling.
>
> Four things.
>
> 1. **Swinney and Woods.** Their full text, for the settings behind their power-spectral-density,
>    spectrogram, histogram and constellation inputs to a ResNet50: image size, window, overlap,
>    normalisation, and the training settings. Also what their fold granularity is, and what the
>    "over 91%" figure refers to.
> 2. **Shulman.** Whether their split groups segments by flight, or shuffles segments freely.
> 3. **Kılıç.** The support-vector-machine grid, including its step.
> 4. **Same model, different input.** Any published table that feeds one model several different
>    input representations of drone radio recordings and reports each score. I have my own
>    measurements of this and want an external comparison beside them.
>
> Verify every number at its source and name the table. Write "not checked" beside anything you
> cannot open.

---

## Prompt 8 — Matbench, the models outside the leaderboard's two

> I have the two leaderboard protocols I need already. I need the models beside them.
>
> **Matbench v0.1** (Dunn, Wang, Ganose, Dopp, Jain, npj Computational Materials 2020; leaderboard
> at matbench.materialsproject.org). Six regression tasks on inorganic compounds, nested
> five-fold cross-validation with `KFold(5, shuffle=True, random_state=18012019)`, metric mean
> absolute error.
>
> Two things.
>
> 1. **Models.** One table, one row per model that has been run on Matbench's six regression tasks
>    beyond the random forest and MODNet entries, giving its mean absolute error per task, the
>    leaderboard entry or paper the score came from, and its code. Cover at least ALIGNN, coGN,
>    CrabNet, MODNet's later genetic version and Automatminer. For each, read the code and give the
>    settings: architecture, featuriser, feature selection, optimiser, learning rate, batch size,
>    epochs, with file and line.
> 2. **Which of them take a fixed-length feature vector.** My method needs models that fit on a
>    table of features, not on a crystal graph. Say for each model whether its input is a feature
>    vector, a graph or a structure, and give the measured cost per task where any source reports it.
>
> Verify every score at its source and name the leaderboard entry or table. Write "not checked"
> beside anything you cannot open.

---

## Prompt 9 — ProteinGym, position-invariant input representations

> I need input representations for a protein-variant benchmark, under a constraint that rules out
> the obvious ones.
>
> **ProteinGym v1.3**, the substitution benchmark, supervised setting (Notin et al., ProteinNPT).
> One sample is one variant of one protein, labelled with a measured fitness. The published
> baselines put a one-dimensional convolution and a mean-pooling head on a protein language model's
> embeddings, with a learned scalar for a zero-shot score, trained for 10,000 steps at batch 64.
> My folds split by sequence position, so the training folds and the test fold never share a
> mutated position.
>
> Three things.
>
> 1. **Input representations that survive position-disjoint folds.** One-hot encodings and BLOSUM
>    scores at a position are degenerate under my folds, because a position never appears in both
>    training and test. Give every input representation of a protein variant that still carries
>    signal when the mutated position is unseen: pooled language-model embeddings, amino-acid
>    composition, physicochemical descriptors of the substitution, structural and solvent-accessibility
>    features, conservation statistics, and whatever else the field uses. For each, give its
>    definition, feature count, implementation detail, source with a link, and whether it is a whole
>    model input or features added beside.
> 2. **A comparison on a feature vector.** The published baselines' head cannot be matched by a model
>    fitted on a fixed-length feature vector, so their Spearman values are not a comparison for me.
>    Find any published result that fits an ordinary model — gradient boosting, random forest,
>    support vector machine, ridge — on fixed-length features of ProteinGym variants, with its
>    Spearman and the table it came from. If none exists, say so plainly.
> 3. **Cost.** Measured or reported cost per variant for each embedding model, including MSA
>    Transformer and Tranception, and whether Tranception's weights need an access request.
>
> Verify every score at its source and name the table. Write "not checked" beside anything you
> cannot open.
