# Paper 3 search and base score locations on ARC

Adelaide's 16 December ledger snapshot covers four datasets. The run directory is
`/data/stat-ecr/scat9264/papers/run_2026_11_03`. All paths below are relative to it.

| Dataset | Completed pruned outer folds | Completed full outer folds |
|---|---|---|
| herg_ki | 0, 1, 2, 3, 4 | 0, 1, 2, 3, 4 |
| caco2 | 0, 1, 2 | None |
| qm9 | None | None |
| logd | None | None |

The ledger marked these searches ok. The pruned files were present for all eight completed folds.
For herg_ki the pruned scores passed the check for svm and dnn at all eight budgets on every fold.
The full files and individual base scores have not been verified on ARC.

| Search | Saved search | Matching base representation files |
|---|---|---|
| Pruned | `cache_pruned/result_db/{dataset}__ocv5f{fold}s42.db` | `cache_pruned/baselines/{dataset}__ocv5f{fold}s42__*.pkl` |
| Full | `cache_full/result_db/{dataset}__ocv5f{fold}s42.db` | `cache_full/baselines/{dataset}__ocv5f{fold}s42__*.pkl` |

The filename pattern locates candidates. In each base file, `_cache_meta` identifies the representation, model, metric, seed, inner folds, objective and label and group hashes. Match these to the same clean predictive search, excluding tuned and noise variants. The base scores are in `payload['score']` and `payload['fold_scores']`. Use the matching search directory for each comparison.

These paths follow `_baseline_cache_path`, `_make_baseline_meta` and `nested_cv_cache_namespace` in `src/kirby/find_best_hybrid.py`. No server caches were changed.
