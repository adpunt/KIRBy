# Category T models: candidates, hyperparameter values found, windows and lags, with sources

Research agent report, 2026-12-02. Read-only. Options only, not decisions. Web copies in `T_web/`.
Datasets (Adelaide's local-testing list): FI-2010, Qlib CSI300 Alpha158, corporate bonds, option panel, LOBench, MASTER.

## How the published networks predict at every time step
- Every network found on these six datasets predicts from a sliding window: one output per window, at the window's last step; the window moves one step at a time.
- Qlib LSTM `out[:, -1, :]`, Transformer `[:, -1, :]`, TCN `output[:, :, -1]`; MASTER label `data[:, -1, -1]`; TLOB paper 5 "final time step". DeepLOB paper IV says "at each time step"; its code not checked.
- No source trains one pass emitting a label at every step on these datasets.
- Bond panel: one label per firm per month, 311-624 firms per month, 218 months. Option panel: one label per stock per month, 18.3% of the stock-by-month grid filled. Both from finance_search_2026-12-02.json; data files not opened.

## Candidates and where published
- DeepLOB, TransLOB: FI-2010, LOBench v1, LOBCAST re-run.
- LOBCAST's 15 models: FI-2010.
- MLPLOB, TLOB (Berti 2025): FI-2010; TLOB is the LOBench release's supervised reference (no score).
- LOBench v1 models (CNN2, LSTM, Transformer, iTransformer, TimesNet, TimeMixer, SimLOB): LOBench old protocol.
- Qlib LSTM, GRU, ALSTM, GATs, TRA, Transformer, Localformer, TCN, SFM, TFT, MLP, TabNet: Qlib CSI300 Alpha158. HIST: Alpha360 only.
- MASTER: MASTER CSI300/CSI800. MASTER-paper baselines (LSTM, GRU, TCN, Transformer, GAT, DTML, XGBoost): MASTER's original data (not downloadable).
- StockMamba: MASTER's split via Qlib.
- Trees/vector: Qlib LightGBM, XGBoost, CatBoost, DoubleEnsemble, Linear (Alpha158); Bell et al. RF, XGBoost, EBM, LASSO, OLS (bonds); SVM, RF, XGBoost (FI-2010, TLOB Table 3); ridge, SLFN (Ntakaris, FI-2010); IPCA K latent factors (option panel; only model published there).
- Interval models: none found for per-time-step prediction.
- Per-time-step FCN/ResNet/Inception: none on these datasets. U-Time (arXiv 1910.11162) outputs a label per point, not causal, sleep staging, settings not checked. Causal convolutions found: TCN, TransLOB.

## Hyperparameters
DeepLOB (arXiv 1808.03668 IV-V): convs 1x2@16 stride 1x2, 1x2 stride 1x2, 1x10; Inception@32 (1x1, 3x1, 5x1, max-pool); LSTM 64; leaky ReLU 0.01; input 100 events x 40; Adam eps 1, lr 0.01; batch 32; stop after 20 epochs without validation gain (~100 epochs); LOBCAST 100 epochs. F1 % FI-2010 Setup 2 k=10/20/50: 83.40/72.82/80.35; LOBCAST re-run 71.4±5.3; TLOB Table 3 h=10/20/50/100: 71.1/62.4/75.4/77.6.

TransLOB (arXiv 2003.00130): 5 dilated causal convs, 14 features, kernel 2, dilation 1-16; model dim 15; 2 shared-weight transformer blocks, 3 heads, inner 60, causal mask; FF 64; dropout 0.1; Adam lr 1e-4 (LOBCAST 1e-3 on LOB-2021/22); batch 32 (LOBCAST 128 on LOB-2021/22); 150 epochs (LOBCAST 100 on LOB-2021/22); input 100x40. F1 % Setup 2 k=10/20/50/100: 88.66/80.65/88.20/91.61; LOBCAST re-run 59.4±2.6.

LOBCAST (arXiv 2308.01915 Table 5; FI-2010 / LOB-2021-22): grid where unspecified batch {16,32,64,128,256}, lr {1e-2..1e-5}.
LSTM 1e-3/1e-4 Adam 32/64 100ep; MLP 1e-3/1e-5 Adam 64/64 100; CNN1 1e-4/1e-4 Adam 64/32 100; CTABL 1e-2/1e-3 Adam 256/64 200; DAIN 1e-4/1e-4 RMSprop 32/64 100 dropout 0.5; CNNLSTM 1e-3/1e-3 RMSprop 32/128 20/100 dropout 0.1; CNN2 1e-3/1e-3 RMSprop 32/128 100; TLONBoF 1e-4/1e-5 Adam 128/32 100; BINCTABL 1e-3/1e-3 Adam 128/32 200; DEEPLOBATT 1e-3/1e-4 Adam 32/128 100; AXIALLOB 1e-2/1e-2 SGD 64/64 50; ATNBoF 1e-3/1e-5 Adam 128/32 80 dropout 0.2; DLA 1e-2/1e-3 Adam 256/64 100.
F1 % mean over k {1,2,3,5,10}, 5 seeds: BINCTABL 82.6, DLA 73.4, AXIALLOB 73.4, CTABL 69.6, DEEPLOBATT 67.3, LSTM 63.4, CNNLSTM 63.2, CNN1 58.1, DAIN 55.6, CNN2 50.5, TLONBoF 49.7, MLP 48.0, ATNBoF 40.9.

MLPLOB/TLOB (arXiv 2502.15757 App. A Table 10): searched optimizer {Adam, Lion}, sequence {64,128,256,384,512}, lr {1e-3,3e-4,1e-4}, layers {2,3,4,6}. TLOB: Adam, seq 128, lr 1e-4, 4 layers, 1 head. MLPLOB: Adam, seq 384, lr 3e-3, 3 layers. Bilinear normalisation first layer. F1 % h=10/20/50/100: MLPLOB 81.64/84.88/91.39/92.62; TLOB 81.55/82.68/90.03/92.81. LOBench release tlob2025: batch 128, lr 3e-4, wd 1e-5, 18 epochs, patience 6, balanced weights, d_model 96, 3 seeds.

LOBench v1 (arXiv 2505.02139): latent 256 all models, Adam, 100 epochs, input 100x40, step 1. Release adaptation config: batch 128, lr 3e-4, wd 1e-5, latent 128, d_model 96, 4 heads, mask 0.4, 18 epochs patience 6. No release score.

Qlib (github.com/microsoft/qlib commit 54355232, examples/benchmarks/*/workflow_config_*_Alpha158.yaml; split train 2008-14, valid 2015-16, test 2017-01 to 2020-08; label Ref($close,-2)/Ref($close,-1)-1; README = mean of 20 seeds). Sequence models keep 20 Alpha158 features (FilterCol), incl. Transformer/Localformer/TCN although README says Alpha158.
- LSTM: hidden 64, 2 layers, dropout 0, lr 1e-3, 200 ep, early stop 10, batch 800, MSE, window 20. IC 0.0318.
- GRU: as LSTM, lr 2e-4. IC 0.0315.
- ALSTM: GRU core, lr 1e-3. IC 0.0362.
- GATs: hidden 64, 2 layers, dropout 0.7, lr 1e-4, LSTM base, window 20. IC 0.0349.
- TCN: 5 layers, 32 channels, kernel 7, dropout 0.5, lr 1e-4, early stop 20, batch 2000, window 20. IC 0.0279.
- Transformer: d_model 64, 2 heads, 2 layers, dropout 0, lr 1e-4, 100 ep, early stop 5, batch 8192, reg 1e-3, window 20. IC 0.0264.
- Localformer: as Transformer + Conv1d kernel 3 per layer. IC 0.0356.
- TRA: LSTM backbone 64x2, router LSTM 32, 3 states, tau 1, lr 1e-3, 100 ep, batch 1024, seq 60. IC 0.0404 (TRA_full 0.0440 not checked).
- TabNet (no window): n_d 64, n_a 64, n_steps 5, relax 1.3, batch 4096, lr 0.01, 100 ep, pretrain 50. IC 0.0204.
- MLP (no window): (256,), BatchNorm, LeakyReLU 0.1, dropout 0.05, lr 0.002, batch 8192, wd 2e-4, 8000 steps. IC 0.0376.
- TFT, SFM: settings not checked. IC 0.0358, 0.0379.
- HIST (Alpha360 only): hidden 64, 2 layers, lr 1e-4, needs stock-to-concept file. IC 0.0522.
- LightGBM: MSE, colsample 0.8879, lr 0.2, subsample 0.8789, l1 205.6999, l2 580.9768, max_depth 8, num_leaves 210, 1000 rounds, early stop 50. IC 0.0448.
- XGBoost: colsample 0.8879, eta 0.0421, max_depth 8, n_estimators 647, subsample 0.8789. IC 0.0498.
- CatBoost: RMSE, lr 0.0421, subsample 0.8789, depth 6, leaves 100, Lossguide, Poisson bootstrap. IC 0.0481.
- DoubleEnsemble: 3 LightGBM sub-models, sample re-weighting + feature selection, 28 rounds each. IC 0.0521.
- Linear OLS. IC 0.0397.

MASTER (arXiv 2312.15235; SJTU-DMTai/MASTER commit de8f5855): d_model 256, 4 temporal heads, 2 cross-stock heads, dropout 0.5, beta 5 (CSI300) / 2 (CSI800), 158+63 features, lookback 8 days; lr 1e-5, Adam, one batch = one day, clip 3.0, MSE on trimmed z-scored labels; at most 40 epochs (yaml 40; shipped main.py n_epoch 1; stop at train loss <= 0.95). Ranges in paper: D {128,256,512}, lr {1e-3..1e-6}; supplementary: lookback {4,8,16}, horizon {2,5,7,10}. IC: downloadable files 0.0592 (CSI300) / 0.0480 (CSI800); paper 0.064 / 0.052.
MASTER-paper baselines (supp. Table 1): LSTM 2 layers D 256 lr 1e-3; GRU 2/256/1e-4; TCN 3 layers 32 ch kernel 3 lr 1e-4; Transformer 1 layer D 256 lr 1e-4; GAT LSTM 2/512 lr 1e-4; DTML LSTM 2/256 beta 0.1 lr 1e-5. Grid: layers {1,2,3}, size {128,256,512}. CSI300 IC: XGBoost 0.051, LSTM 0.049, GRU 0.052, TCN 0.050, Transformer 0.047, GAT 0.054, DTML 0.049.
DTML (Yoo 2021): window {10,15}, beta {0.01,0.1,1}, hidden {64,128}, epochs {100,200}, lr {1e-3,1e-4}, dropout 0.15.
StockMamba (doi 10.3390/math14111859; from a summary, not the PDF): d 256, 4/2 heads, Mamba-2 d_ssm 64, T 8, d 5, dropout 0.5, lr 1e-5, <= 20 epochs. IC CSI300/CSI800: StockMamba 0.065/0.059, MASTER 0.058/0.052, HIST 0.053/0.048, LightGBM 0.052/0.047, DTML 0.050/0.045, XGBoost 0.049/0.044, Transformer 0.048/0.042, GRU 0.045/0.040, LSTM 0.040/0.035.

Bond panel (Bell et al., NBER w33320 rev. July 2025, Table B.1 grids, Table 2 test R2; chosen values not reported):
- LASSO alpha (1e-3, 1e-1): 7.99%.
- RF 100 trees; min leaf {1,2,4}; min split {2,4,8}; max features {0.1,0.25,0.5,0.75,1}; depth {2,4,8}: 13.34%.
- XGBoost trees {10,50,100}; depth {5..9}; lr {0.01,0.1,0.3,0.5}; subsample {0.5,0.75,1}; lambda {1,2,4,8}: 11.97%.
- EBM (grid in Table B.1): 12.10%. OLS: -2.34%. Test July 2011 to Aug 2020.

Option panel (Goyal & Saretto RFS 2025, from the search JSON): IPCA K 1-5 (code 1-6), ALS tol 1e-6, 1000 iterations, expanding window. Total R2 K=1..5: 6.70, 8.74, 9.32, 9.77, 10.26%. Uses the factor return realised in the test month. No tree or network published.

FI-2010 vector: SVM / RF / XGBoost F1 % h=10/20/50/100 (TLOB Table 3, from Prata 2024): 35.9/43.2/49.4/51.2; 48.7/46.3/51.2/53.9; 62.4/59.6/65.3/67.6. Settings not given. Ntakaris ridge/SLFN values not found.

## Windows and lags
- FI-2010 window (events): 100 (MLP, LSTM, CNN1, DeepLOB, TransLOB, ATNBoF); 10 (CTABL, BINCTABL); 15 (DAIN, TLONBoF); 300 (CNNLSTM, CNN2); 50 (DEEPLOBATT); 5 (DLA); 40 (AXIALLOB); 128 (TLOB); 384 (MLPLOB). Label horizons 10, 20, 50, 100 (also 30). No lag features in any source.
- LOBench: window 100 snapshots of 3 s; step 8 (release), 1 (v1); horizon 5, threshold 0.0003.
- Qlib Alpha158: rolling windows 5, 10, 20, 30, 60 days; price lag 0 only; sequence models 20 days, TRA 60; Alpha360 = lags 0-59 of 6 fields.
- MASTER: lookback 8 (alternatives 4, 16); horizon 5 (2, 7, 10).
- DTML: window {10,15}; trends over 5-30 days.
- Bonds: ret t, retlag t-1; momentum 6 months skip 1; VaR 36 months; rolling 6y train + 2y valid, or 14y train.
- Options: vol/skew/kurtosis 12 months; autocorrelation 6; stock return 11 skip 1; Max10 3; turnover 1; idio vol 1; expanding window.

## References
- Ntakaris A, Magris M, Kanniainen J, Gabbouj M, Iosifidis A (2018). Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods. J. Forecasting. arXiv 1705.03233.
- Zhang Z, Zohren S, Roberts S (2019). DeepLOB: deep convolutional neural networks for limit order books. IEEE Trans. Signal Processing. arXiv 1808.03668.
- Wallbridge J (2020). Transformers for limit order books. arXiv 2003.00130.
- Prata M, Masi G, Berti L, Arrigoni V, Coletta A, Cannistraci I, Vyetrenko S, Velardi P, Bartolini N (2024). LOB-based deep learning models for stock price trend prediction: a benchmark study. Artificial Intelligence Review 57(5). arXiv 2308.01915. github.com/matteoprata/LOBCAST
- Berti L et al. (2025). TLOB: a novel transformer model with dual attention for price trend prediction with limit order book data. arXiv 2502.15757.
- LOBench: arXiv 2505.02139; huggingface.co/datasets/mythezone/LOBench-A-share-processed; github.com/Financial-Simulation-Lab/LOBench
- Yang X et al. (2020). Qlib: an AI-oriented quantitative investment platform. arXiv 2009.11189. github.com/microsoft/qlib commit 54355232463878d2eebb91fe0ee5fa7fa1f5976c
- Li T et al. (2024). MASTER: market-guided stock transformer for stock price forecasting. AAAI 2024. arXiv 2312.15235. github.com/SJTU-DMTai/MASTER commit de8f58557096abde4216a701b35fc4368158d111
- Yoo J, Soun Y, Park Y, Kang U (2021). Accurate multivariate stock movement prediction via data-axis transformer with multi-level contexts. KDD 2021.
- StockMamba (2026). Mathematics 14(11):1859. doi 10.3390/math14111859. Authors not checked.
- Bai S, Kolter JZ, Koltun V (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv 1803.01271.
- Bell S, Kakhbod A, Lettau M, Nazemi A (2024, rev. 2025). Glass box machine learning and corporate bond returns. NBER WP 33320. Data: Mendeley doi 10.17632/nsv3w5svp7.2
- Goyal A, Saretto A (2025). Are equity option returns abnormal? IPCA says no. RFS 38(6). doi 10.1093/rfs/hhae087. Data/code: Harvard Dataverse doi 10.7910/DVN/4LD1N0
- Perslev M et al. (2019). U-Time. NeurIPS 2019. arXiv 1910.11162.

## Not checked
DeepLOB code per-step output; Qlib TRA_full, TFT, SFM; tree settings in MASTER and StockMamba; FI-2010 SVM/RF/XGBoost settings; FI-2010 delta-t and ridge/SLFN values; StockMamba PDF; Goyal-Saretto paper and code.
