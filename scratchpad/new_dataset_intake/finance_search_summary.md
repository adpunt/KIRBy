# Finance dataset search, 2026-12-01 and 2026-12-02

Moved out of INTAKE_STEPS.md on 2026-12-02. Full records: `finance_search_2026-12-02.json`.

### Search of 2026-12-01 (44 candidates checked at their sources)

Full records: `scratchpad/new_dataset_intake/finance_search_2026-12-01.json`. Each record
was written by one agent and re-checked by a second agent; none was re-checked by hand.
Not run: the second search round, and the second check of the Goyal-Saretto option panel
and the American bankruptcy dataset.

Two findings on datasets already marked as going in. Both are for Adelaide to decide.
- FI-2010: the second agent measured that the stored label follows the price change over
  the PAST k events more than the future change. A rule with no training (direction of
  the past k-event change) scores macro F1 79.8 / 68.0 / 80.3 / 83.3 at 10 / 20 / 50 / 100
  events ahead on the test days. Best published: 82.2 / 84.9 / 91.4 / 93.1. LightGBM on
  the 144 shipped features of one event scores 38 to 47. The files for test days 9 and 10
  are scaled with statistics that include earlier test days.
- VOLARE: the download needs an account, requested through a Google Form and set up by
  hand. The best model beats Log-HAR by 1.1% to 1.6%. No last-value baseline is published.

### Second search round, finished 2026-12-02 (42 more candidates; 86 in total)

Full records of both rounds: `scratchpad/new_dataset_intake/finance_search_2026-12-02.json`.
160 weaker candidates are listed there unchecked. Nothing below is decided.

Free, passed both checks, with tree or linear models on features in the published table:
- Corporate bond returns, Bell, Kakhbod, Lettau, Nazemi (Mendeley Data, doi
  10.17632/nsv3w5svp7.2, CC BY 4.0): 106,265 firm-months, 81 predictors, date split
  35,517 / 5,712 / 65,036. Test R2: random forest 13.34%, EBM 12.10%, XGBoost 11.97%,
  LASSO 7.99%, OLS -2.34%. Historical mean 0.73% (the agent's computation). The authors
  name two look-ahead sources; without one predictor group the score falls to 6-7%.
- Hyperliquid order book, July 2026 (Zenodo 24563234, 92 GB, CC BY 4.0): R2 at 1 second,
  ridge 10.88%, gradient-boosted trees 19.48%. The tree script and two scaling files are
  not shipped, and no feature table is shipped.
- Day-ahead electricity prices, option panel of Goyal and Saretto, realised volatility of
  Bollerslev, Patton and Quaedvlieg, Qlib Alpha158, Chen-Pelger-Zhu: see the first round.
  The second check of the option panel now ran: the published numbers reproduce; a plain
  linear forecast scores R2 2.31% against 0.53% for the past mean (unpublished numbers).

Changed by the second round:
- American bankruptcy dataset: rejected. One ratio alone matches the best published score.
- FI-2010: a third agent repeated the past-move rule (macro F1 0.798 / 0.688 / 0.803 /
  0.832). Best published models beat the rule by 10 to 16 points at 20, 50 and 100 events
  and by about 2 points at 10 events.
