# Category S interval models: hyperparameter values found, with sources

Research agent report, 2026-12-02. Read-only. Options only, not decisions.
Papers in `dl_papers/`, code in `dl_code/` (this folder).
aeon = aeon 1.3.0 installed; BIF = aeon/base/_estimators/interval_based/base_interval_forest.py;
redux-config = tsml-eval v0.2.1 set_bakeoff_classifier.py (= tsc-bakeoff-2024 interval block); redux-README = tsc-bakeoff-2024 README "Classifier parameters".
Not checked: c-RISE paper (paywall); STSF ICDM 2020 paper (bot protection); R-STSF DMKD final text (only arXiv v1 read).

## 1. TSF (Deng et al. 2013)
- trees: 500 (Deng 5.1; HC2 Fig. 4 caption; redux-config; redux-README); 200 (aeon _tsf.py:152; aeon v0.6.0).
- intervals: O(sqrt M) sizes x O(sqrt M) starts per node (Deng 4.2, Alg. 1); sqrt(m) per tree (redux 4.3.1; HC2); aeon "sqrt" = int(sqrt m * sqrt d) (_tsf.py:153; BIF:455-458).
- min interval: 1 (Deng Alg. 1); 3 (aeon _tsf.py:154; forced in _random_intervals.py:259-261).
- max interval: M (Deng); inf = series length (aeon _tsf.py:155).
- statistics: mean, SD, slope (Deng 3, 5.1); redux says mean, variance, slope.
- attribute subsample: none. Only one value found.
- base: time series tree, Entrance gain, 20 thresholds (Deng 4.1, 5.1); aeon DecisionTreeClassifier(entropy) (BIF:358-360).
- representation: raw only. Only one value found.
- multivariate: not in Deng; aeon yes, random channel per interval, count scales with sqrt d.

## 2. RISE (Lines 2018; c-RISE Flynn 2019 not checked)
- trees: 500 (Lines 6; HC2; redux-config; redux-README); 200 (aeon _rise.py:138).
- intervals: one random interval per tree, first tree whole series (Lines 6, Alg. 2); aeon n_intervals=1 (_rise.py:168).
- min interval: no number in Lines; 16 (redux-config); 3 (aeon _rise.py:139).
- max interval: m (Lines); inf (aeon).
- features: power spectrum + ACF (Lines 6); aeon periodogram (mean padding) + ACF (_rise.py:157-162).
- ACF lags: 100 (aeon _rise.py:141; redux-README); not found in Lines.
- base: decision tree (Lines); aeon DecisionTreeClassifier(entropy).
- multivariate: aeon yes, random channel per interval; papers not checked.

## 3. STSF (Cabello 2020)
- trees: 500 (authors' Main.m:5; HC2; redux-config; redux-README); 200 (aeon _stsf.py:131).
- interval search: random cut point, recursive halving keeping the half with higher Fisher score (authors' GetCandidateAggFeats.m:7, SupervisedSearch.m:5-10); aeon supervised, randomised_split_point=False.
- min interval: 2 (authors, recursion stops below 4); 3 (aeon _stsf.py:132).
- statistics: mean, SD, slope, median, IQR, min, max. Only one value found.
- representations: raw, periodogram, first difference. aeon pads periodogram to a power of 2; authors do not.
- base: MATLAB fitctree deviance (authors); aeon DecisionTreeClassifier(entropy).
- bagging: authors oversample minority classes, then bootstrap per tree (stsf_train.m:16-48); aeon trains each tree on all cases (docstring says class-balanced bagging; code does not).
- multivariate: authors' code univariate; aeon yes, supervised search per channel.

## 4. R-STSF (Cabello 2024)
- trees: 500 (arXiv v1 5; authors rSTSF_functions.py:554; redux-config; redux-README); 200 (aeon _rstsf.py:82; tsml 0.3.0).
- interval-extraction runs d: 50 = 0.1 x trees (arXiv 3-4, 6; authors :553; aeon _rstsf.py:83). Only one value found.
- min interval: 2 (4 for slope) (authors :269); 3 (aeon).
- statistics: 9 (mean, SD, slope, median, IQR, min, max, mean crossings, count above mean). Only one value found.
- representations: raw, periodogram, first difference, AR coefficients (Burg, lag 12(m/100)^(1/4)). Periodogram padding differs as STSF.
- base: ExtraTrees entropy, max_features sqrt, class_weight balanced (arXiv 6; authors :600; aeon _rstsf.py:126-133). arXiv 6 also tests RF trees sqrt, RF all features, ExtraTrees 1 feature.
- class balance: authors oversample + balanced weights; aeon balanced weights only.
- multivariate: future work (arXiv 8); aeon yes, per channel.

## 5. CIF (Middlehurst 2020)
- trees: 500 (CIF Alg. 1; HC2 Table 2; redux-README); 200 (aeon _cif.py:173). Redux sources disagree: README says 500, redux-config passes none, so the published run used aeon 0.6.0's 200.
- intervals: sqrt d * sqrt m per tree. Only one value found.
- min interval: 3. Only one value found.
- max interval: m (CIF Alg. 1); m/2 (HC2 Table 2; redux-README); inf (aeon _cif.py:176; so the redux run had no m/2 cap).
- features: catch22 + mean, SD, slope = 25. Only one value found.
- attribute subsample: 8 (CIF 3; HC2; redux-README; aeon code _cif.py:177; aeon docstring says None).
- base: time series tree (CIF); aeon DecisionTreeClassifier(entropy), ContinuousIntervalTree optional.
- multivariate: random channel per interval, k scaled by sqrt d (CIF; redux); aeon yes.

## 6. DrCIF (HC2, Middlehurst 2021)
- trees: 500 (HC2 Alg. 3, Table 2; redux-config; redux-README); 200 (aeon _drcif.py:187).
- intervals per representation: 4 + sqrt d * sqrt rm / 3 (HC2; redux; aeon (4,"sqrt-div") _drcif.py:188; docstring says "sqrt").
- min interval 3. Only one value found.
- max interval: rm/2 (HC2); m/2 (redux-README); 0.5 x representation length (aeon _drcif.py:190).
- features: catch22 + mean, SD, slope, median, IQR, min, max = 29. Only one value found.
- attribute subsample 10. Only one value found.
- representations: raw, first difference, periodogram. Only one value found.
- base: time series tree (HC2); aeon DecisionTreeClassifier(entropy).
- multivariate: random channel per interval (HC2; aeon).

## 7. QUANT (Dempster 2024)
- base: ExtraTrees 200 trees, 10% of features per split, entropy (arXiv 3.4, 4.2.4-4.2.5; authors run.py:31-32, 314-318; redux-README; aeon _quant.py:126-132, no argument for tree count).
- trees tested: 50, 800 vs 200 (Fig. 14). Features per split tested: sqrt p, 0.2p vs 0.1p (Fig. 16); 5% mentioned (4.2.5).
- interval depth: min(6, floor(log2 n)+1) (arXiv 3.2); 6 (redux-README; authors; aeon); tested 4, 8 (Fig. 9).
- quantiles per interval: m/4 (arXiv 3.3; authors; aeon); tested m/16 (Fig. 9), m/2, m/8, m (Fig. 8).
- intervals: fixed dyadic + half-shifted copy. Only one value found.
- representations: raw; first difference (moving average 5); second difference; |rFFT|. Only one value found.
- multivariate: future work in the papers; authors' current quant.py handles it per channel (per aaltd2024); aeon yes.

## Local script b11_ucr_crop_views.py (read only)
- TSF line 662, DrCIF line 660, R-STSF line 661: n_estimators=500, else aeon defaults. QUANT line 652: defaults (200 trees). n_jobs = SLURM_CPUS_PER_TASK, default 4 (line 636).

## References
- Deng H, Runger G, Tuv E, Vladimir M (2013). A time series forest for classification and feature extraction. Information Sciences 239:142-153. doi:10.1016/j.ins.2013.02.030; arXiv:1302.2277.
- Lines J, Taylor S, Bagnall A (2018). Time series classification with HIVE-COTE: the hierarchical vote collective of transformation-based ensembles. ACM TKDD 12(5). doi:10.1145/3182382.
- Flynn M, Large J, Bagnall T (2019). The contract random interval spectral ensemble (c-RISE). HAIS 2019, LNCS, 381-392. doi:10.1007/978-3-030-29859-3_33. Not checked.
- Cabello N, Naghizade E, Qi J, Kulik L (2020). Fast and accurate time series classification through supervised interval search. IEEE ICDM 2020, 948-953. doi:10.1109/ICDM50108.2020.00107. Not checked.
- Cabello N, Naghizade E, Qi J, Kulik L (2024). Fast, accurate and explainable time series classification through randomization. DMKD 38:748-811. doi:10.1007/s10618-023-00978-w. Read as arXiv:2105.14876v1.
- Middlehurst M, Large J, Bagnall A (2020). The Canonical Interval Forest (CIF) classifier for time series classification. IEEE Big Data 2020. doi:10.1109/BigData50022.2020.9378424; arXiv:2008.09172.
- Middlehurst M, Large J, Flynn M, Lines J, Bostrom A, Bagnall A (2021). HIVE-COTE 2.0: a new meta ensemble for time series classification. Machine Learning 110:3211-3243. doi:10.1007/s10994-021-06057-9; arXiv:2104.07551. Author list not checked against the PDF.
- Dempster A, Schmidt DF, Webb GI (2024). quant: a minimalist interval method for time series classification. DMKD 38:2377-2402. doi:10.1007/s10618-024-01036-9; arXiv:2308.00928.
- Middlehurst M, Schäfer P, Bagnall A (2024). Bake off redux. DMKD 38:1958-2031. doi:10.1007/s10618-024-01022-1; arXiv:2304.13029v3. Correction doi:10.1007/s10618-024-01040-z (not read).
- Code: github.com/angus924/quant; github.com/stevcabello/r-STSF; github.com/stevcabello/STSF; github.com/time-series-machine-learning/tsc-bakeoff-2024; tsml-eval v0.2.1 (aeon==0.6.0, tsml==0.3.0); aeon 1.3.0.
