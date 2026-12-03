# Category S networks: hyperparameter values found, with sources

Research agent report, 2026-12-02. Read-only. Not a decision; options only.
Paper text extracted to `pdfs/`, repository code to `gh/` (this folder).
[web] = read as web text, no line numbers. Gohr 2019 paper not checked (eprint 403); all Gohr values from agohr/deep_speck.

## 1. MLP (Wang, Yan & Oates 2017)
- hidden layers: 3 x 500 (Wang II-A; review 3.2.1; aeon `classification/deep_learning/_mlp.py:115-116`; tsai `models/MLP.py:13`). Only one value found.
- activation: ReLU. Only one value found.
- dropout: {0.1,0.2,0.3} input/hidden/softmax (Wang II-A); 0.1,0.2,0.2,0.3 (review 3.2.1; dl-4-tsc [web]; cauchyturing [web]; aeon `networks/_mlp.py:92-94,130`); tsai ps=[0.1,0.2,0.2], fc_dropout 0 (`MLP.py:13-14`).
- optimizer: Adadelta lr 0.1, rho 0.95, eps 1e-8 (Wang III-A); AdaDelta lr 1.0 (review Table 2); Adadelta() Keras defaults (dl-4-tsc, cauchyturing [web]; aeon `_mlp.py:208`, docstring at :84 wrongly says Adam); tsai Adam lr 1e-3, wd 0.01 (`tsai/tslearner.py:29`).
- LR schedule: ReduceLROnPlateau factor 0.5, patience 200, min_lr 0.1 (dl-4-tsc, cauchyturing [web]; aeon `_mlp.py:259-260`); review 3.3 says 0.5/50/1e-4 for FCN, ResNet and MLP.
- epochs: 5000 (review Table 2; dl-4-tsc; cauchyturing); 2000 (aeon `_mlp.py:121`).
- batch: 16 (review Table 2; aeon `_mlp.py:122`); min(N/10,16) (dl-4-tsc, cauchyturing); tsai [64,128].
- selection: lowest training loss (Wang III-A; review 3.3; aeon `_mlp.py:264`). No early stopping in any source.
- loss: categorical cross-entropy. Only one value found.

## 2. FCN (Wang 2017)
- filters 128,256,128. Only one value found.
- kernels: 8,5,3 (Wang II-B; review 3.2.2; aeon `networks/_fcn.py:90`; dl-4-tsc); 7,5,3 (tsai `FCN.py:12`).
- stride 1, same padding, GAP, softmax; BN then ReLU. Only one value found.
- optimizer: Adam lr 1e-3 (Wang III-A; review Table 2; aeon `_fcn.py:219`); tsai Adam 1e-3, wd 0.01.
- LR schedule: ReduceLROnPlateau 0.5/50/1e-4 (review 3.3; dl-4-tsc; aeon `_fcn.py:276-277`); tsai fit_one_cycle if used.
- epochs: 2000 (review Table 2; dl-4-tsc; aeon `_fcn.py:133`).
- batch: 16 (review; aeon `_fcn.py:134`); min(N/10,16) (dl-4-tsc); tsai [64,128].
- selection: lowest training loss. loss: categorical cross-entropy.

## 3. ResNet (Wang 2017)
- 3 blocks x 3 convolutions. Only one value found.
- filters: 64,128,128 (Wang II-C; dl-4-tsc; aeon `networks/_resnet.py:127`; tsai `ResNet.py:23-27`); "fixed to 64" (review 3.2.3 text); aeon docstring `_resnet.py:21` says [128,64,64], disagrees with its code.
- kernels: 8,5,3 (review; aeon `networks/_resnet.py:128`); 7,5,3 (tsai `ResNet.py:24`).
- shortcut: 1x1 conv + BN when channels change.
- optimizer: Adam lr 1e-3 (Wang; review Table 2; dl-4-tsc); Adam lr 0.01 (aeon `classification/deep_learning/_resnet.py:216`).
- LR schedule: 0.5/50/1e-4 (review; dl-4-tsc; aeon `_resnet.py:279-280`).
- epochs: 1500 (review Table 2; dl-4-tsc; aeon `_resnet.py:133`). Only one value found.
- batch: 16 (review Table 2); min(N/10,64) (dl-4-tsc); min(N/10,16) (cauchyturing); 64 (aeon `_resnet.py:138`; InceptionTime paper Sec. 5 for its ResNet(5)).
- ensemble: ResNet(5) as comparator (InceptionTime Sec. 5). Runs: 10 per dataset (review 4.2).

## 4. Gohr 2019 ResNet (agohr/deep_speck only)
- input: 64 bits -> (4,16) -> 16 x 4 (`train_nets.py:29-30`).
- initial conv: num_filters, kernel 1, BN, ReLU (`:33`).
- depth: 5 (`make_resnet` default, `:26`); 1 (`train_speck_distinguisher` default, `:58`; readme:75, supplied nets); 10 (`train_5_rounds.py:3`; readme:6).
- filters 32; kernel 3 (two convs per block, `:39,42`). Only one value found each.
- dense: 64, 64, each BN+ReLU, then sigmoid (`:26,48,51,54`).
- L2: 1e-4 (`make_resnet` default); 1e-5 (passed by training function, `:60`).
- optimizer: Adam, Keras defaults (`:61`). LR: cyclic 0.002 -> 0.0001, restart every 10 epochs (`:17-19,68`).
- epochs: argument; 200 in `train_5_rounds.py:3`. batch: 5000 (`:14`).
- data: 10^7 train, 10^6 validation (`:63-64`). loss: MSE (`:61`). selection: best val_loss (`:22`).

## 5. Inception / InceptionTime (Ismail Fawaz 2020)
- depth: 6 (paper 3.1, 6; hfawaz `inception.py:13`; aeon `_inception_time.py:193`; tsai `InceptionTime.py:38`); studied 1,3,8,9,12 (Sec. 6.3); 9 second-best (6.6).
- residual every 3 modules (`inception.py:84`).
- filters: 32 (paper 3.1; aeon `:180`; tsai); studied 4,8,16,64,128 (Fig. 22); 16 second-best.
- kernels: {10,20,40} (paper 3.1; hfawaz; aeon `:182`); tsai {39,19,9}; studied {2,4,8} ... {32,64,128} (6.4); largest 32 second-best.
- bottleneck: 32 (paper; aeon `:192`); studied 2,4,8,16,64, none; 64 second-best.
- max pool 3 + 1x1 conv; BN, ReLU; GAP, softmax.
- ensemble: 5 (paper 3.2; aeon `:179`; Bake off redux 4.7.3); studied 1,2,5,10,20,30 (Fig. 11).
- optimizer: Adam Keras defaults (`inception.py:94`; aeon `:681`). LR: 0.5/50/1e-4 (`inception.py:97`; aeon `:743-744`).
- epochs: 1500 (`inception.py:13`; aeon `:204`). Paper states none.
- batch: 64 (paper 6; aeon `:202`); studied 16,32,128 (6.1); 32 second-best; tsai [64,128].
- selection: training loss. loss: categorical cross-entropy.

## 6. LITE / LITETime (DSAA 2023 text not checked; values from extension arXiv 2409.02869v2)
- 3 layers: standard conv with multiplexing + custom filters; then 2 depthwise-separable (ext. 3.3; LITE repo `src/classifiers/lite.py:207`).
- filters: 32 (ext. 4.2; `lite.py:23`; aeon `_lite_time.py:142`); 96 without multiplexing (`lite.py:157`).
- kernel: 40, halved per layer (ext. 4.2; `lite.py:24,46,235`; aeon `_lite_time.py:143`, `networks/_lite.py:400,411`).
- custom filters: [2..64] increase/decrease, [6,12,24,48,96] peak (ext. 4.2; `lite.py:54,125`; aeon `networks/_lite.py:94`).
- dilation 1,2,4 (ext. 4.2; `lite.py:243-244`; aeon `networks/_lite.py:406-407`).
- ensemble: 5 (ext. 4.4.3; repo `main.py:35`; aeon `_lite_time.py:140`; Bake off redux 4.7.5); 7 possibly better (ext. 4.4.3, from a summary, not quoted).
- optimizer Adam defaults; LR 0.5/50/1e-4 (`lite.py:263-264`; aeon `_lite_time.py:626-627`).
- epochs: 1500 (ext. 4.2; aeon `_lite_time.py:155`); repo default 2 (`lite.py:25`, not overridden).
- batch 64. Only one value found. selection: training loss. loss: categorical cross-entropy.

## 7. LSTM and GRU
- No pure LSTM/GRU classifier in the review, Bake off redux or aeon classification. Review 2.2.3 says RNNs were rarely applied to TSC.
- LSTM-FCN (Karim 2018) / MLSTM-FCN (Karim 2019): cells 8, 64 or 128 (LSTM-FCN IV; MLSTM-FCN 4; titu1994 CELLS=[8,64,128]); default 8. Dropout after LSTM 0.8. FCN branch 128/256/128, kernels 8/5/3. SE ratio 16 (MLSTM only). Adam lr 1e-3 -> 1e-4, factor 1/cbrt(2) after 100 epochs without improvement. Epochs 2000 (LSTM-FCN), 250 (MLSTM-FCN), 50 (code default). Batch 128. Selection: training loss.
- tsai LSTM/GRU (`models/RNN.py:13`): hidden 100, 1 layer, dropout 0, unidirectional.
- tsai LSTM_FCN (`RNN_FCN.py`): hidden 100, rnn_dropout 0.8, conv 128/256/128, kernels 7/5/3.
- aeon RecurrentNetwork (`networks/_rnn.py:60-67`): simple RNN, 64 units, 1 layer. aeon RecurrentRegressor: lstm 64 units, dropout 0.2/0.2, 100 epochs, batch 32, Adam 1e-3.

## 8. Transformer (Zerveas 2021; tsai TST)
- d_model: 128 (Table 14; tsai `TST.py:133`); 64/128/256 per dataset (Table 17); 64 (options.py [web]).
- heads: 16 (Table 14; tsai); 8 or 16 (Table 17); 8 (options.py).
- layers: 3 (Table 14; options.py; tsai); 1 or 3 (Table 17).
- feed-forward: 256 (Table 14; options.py; tsai); 256 or 512 (Table 17).
- Table 17 (blocks/heads/d_model/d_ff): EthanolConcentration 1/8/64/256; FaceDetection 3/8/128/256; Handwriting 1/8/128/256; Heartbeat 1/8/64/256; JapaneseVowels 3/8/128/256; PEMS-SF 1/8/128/512; SCP1 3/8/128/256; SCP2 3/8/128/256; SpokenArabicDigits 3/8/64/256; UWave 3/16/256/256.
- dropout 0.1; gelu; BatchNorm (LayerNorm compared, Table 11). Only one value found each.
- positional encoding: learnable (Table 13; README); fixed (options.py).
- optimizer: RAdam (README); Adam (options.py). Paper names none. lr 1e-3. Only one value found.
- batch: 128 (Table 14; README fine-tune); 64 (options.py); 32 (README pretrain).
- epochs: 400 (options.py; README from scratch); 100 (fine-tune); 700 (pretrain).
- validation 80/20 of the training set (paper Sec. 4). loss: cross-entropy.

## 9. Attention pooling, then linear
- Published TSC use applied directly to the input: none found (five searches).
- On top of an encoder: LDAC-Net (arXiv 2608.25646; AdamW 5e-4, wd 1e-4, batch 32, 100 epochs, cosine, from a summary); Sea-Net (arXiv 2610.17939; MILLET-style pooling after a CNN).
- Library heads, no published settings: tsai `AttentionalPool1d` (`layers.py:706-723`), `GlobalWeightedAveragePool1d` (`layers.py:685-703`).

## Bake off redux (Middlehurst, Schäfer & Bagnall 2024)
- Deep learners: CNN, ResNet, InceptionTime, H-InceptionTime, LITETime (4.7). No MLP, FCN, LSTM, GRU, transformer.
- Training settings: none stated (Appendix A lists none for deep learners); tsml-eval v0.2.1. Ensembles of 5. 30 stratified resamples.

## References
- Wang Z, Yan W, Oates T (2017). Time series classification from scratch with deep neural networks: a strong baseline. IJCNN 2017. DOI 10.1109/IJCNN.2017.7966039; arXiv:1611.06455.
- Ismail Fawaz H, Forestier G, Weber J, Idoumghar L, Muller P-A (2019). Deep learning for time series classification: a review. DMKD 33:917-963. DOI 10.1007/s10618-019-00619-1; arXiv:1809.04356.
- Ismail Fawaz H, Lucas B, Forestier G, Pelletier C, Schmidt DF, Weber J, Webb GI, Idoumghar L, Muller P-A, Petitjean F (2020). InceptionTime: finding AlexNet for time series classification. DMKD 34:1936-1962. DOI 10.1007/s10618-020-00710-y; arXiv:1909.04939.
- Ismail-Fawaz A, Devanne M, Berretti S, Weber J, Forestier G (2023). LITE: Light Inception with boosTing tEchniques for Time Series Classification. IEEE DSAA 2023. DOI 10.1109/DSAA60987.2023.10302569 (not checked).
- Ismail-Fawaz A et al. Look Into the LITE in Deep Learning for Time Series Classification. Int. J. Data Science and Analytics. arXiv:2409.02869 (year, DOI not checked).
- Gohr A (2019). Improving attacks on round-reduced Speck32/64 using deep learning. CRYPTO 2019, LNCS 11693:150-179. DOI 10.1007/978-3-030-26951-7_6; IACR ePrint 2019/037 (text not checked). Code: github.com/agohr/deep_speck.
- Karim F, Majumdar S, Darabi H, Chen S (2018). LSTM fully convolutional networks for time series classification. IEEE Access 6:1662-1669. DOI 10.1109/ACCESS.2017.2779939; arXiv:1709.05206.
- Karim F, Majumdar S, Darabi H, Harford S (2019). Multivariate LSTM-FCNs for time series classification. Neural Networks 116:237-245. DOI 10.1016/j.neunet.2019.04.014; arXiv:1801.04503.
- Zerveas G, Jayaraman S, Patel D, Bhamidipaty A, Eickhoff C (2021). A transformer-based framework for multivariate time series representation learning. KDD 2021. DOI 10.1145/3447548.3467401; arXiv:2010.02803.
- Middlehurst M, Schäfer P, Bagnall A (2024). Bake off redux: a review and experimental evaluation of recent time series classification algorithms. DMKD. DOI 10.1007/s10618-024-01022-1; arXiv:2304.13029.
- Zhang X, Han L, Shi Y, Sobeih T (2026). LDAC-Net. arXiv:2608.25646.
- Rehman UU, Mondal T (2026). Sea-Net. arXiv:2610.17939.
