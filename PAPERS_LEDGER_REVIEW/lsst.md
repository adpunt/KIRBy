# LSST · what is ready for the initial sweep

**29 December 2026 · held for review.** Both S tasks have [Step 3 evidence](../PAPER2_DATASETS/lsst_step3.md). The [registered sequence and vector workers](../tests/experiments/papers/lsst_step2_sweep.py) passed small checks on the Mac. Production still needs approval. Preserve the earlier flattened forest, published comparisons and F41 separately.

## What Step 5 can use

All nine isolated worker checks used the same 2,445 training objects and 14 validation objects, one per class. The ordered IDs, class order and labels matched. **These checks verify the calculations.** Fourteen examples cannot establish which input to choose. The archive comparisons use a different test set.

| Model and input | Starting view alone | Added view alone | Both together |
|---|---:|---:|---:|
| Euclidean 1NN · local brightness and excursions | 3/14 | 2/14 | 3/14 |
| 50-tree QUANT · measurements and visit spacing | 5/14 | 1/14 | 5/14 |
| Random forest · fixed interval summaries with host and sky context | 5/14 | 4/14 | 8/14 |

Worker time on the Mac in seconds

| Comparison | Starting view alone | Added view alone | Both together |
|---|---:|---:|---:|
| Excursions | 5.56 | 3.76 | 6.70 |
| Visit spacing | 16.49 | 17.74 | 19.20 |
| Host and sky context | 16.28 | 9.76 | 21.78 |

- [Excursions and context](../PAPER2_DATASETS/lsst_step3.md#what-the-worker-verified) added all 18 trajectories to the starting 38, and all 11 features to the original 798, respectively. The earlier check timed out after writing the context-only result. [Reading the six saved results](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst141evidencea.log) verified them without another fit.
- [Visit spacing](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst151visita_pytest/test_visit_validation0/pair.json) changed two predictions. One became correct and one became incorrect. [Measurements alone](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst151visita_pytest/test_visit_validation0/before/checked.json) used 38 trajectories. [Spacing alone](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst151visita_pytest/test_visit_validation0/alone/checked.json) used 32. Dates, date validity and six counts already occurred in the measurements. [Both together](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst151visita_pytest/test_visit_validation0/after/checked.json) used 62 distinct trajectories and peaked at 780,017,664 bytes. No starting trajectory was lost.
- [The isolated check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac28/test_lsst151visit.py) used the existing [50-tree QUANT example](../tests/experiments/lsst/test_augment.py) and [training-only membership](../tests/experiments/lsst/test_worker.py). The [full QUANT comparison that reached its time limit](../PAPER2_DATASETS/lsst_intake.md#what-the-registered-worker-measured) still needs an ARC check. Preserve its saved baseline. A [separate test](../tests/experiments/lsst/test_step3_inputs.py) checks 30 additional trajectories where only dates and date validity repeat.

## Which comparisons are available

The lists cover every compatible Full default and research comparison with fully specified inputs. The remaining inputs are listed with their restrictions. Each count below is a distinct model setting and standalone view setting that works with at least one listed preprocessing option according to both [compatibility checks](../tests/experiments/lsst/inventory.py). Multiple preprocessing options for the same pair count once. No choice of fold, seed or processing option is implied. Runtime on ARC and HTC remains unmeasured.

| Form of input | [Full default pairs](file:///Volumes/seagate/papers_ledger_20261216/lsst_29_dec_validation_gqx82wxx/full_default_pairs.tsv) | [Research pairs](file:///Volumes/seagate/papers_ledger_20261216/lsst_29_dec_validation_gqx82wxx/research_pairs.tsv) |
|---|---:|---:|
| Sequence | 198 | 4,058 |
| Vector | 1,220 | 1,952 |

- The [six sequence defaults and five vector defaults](file:///Volumes/seagate/papers_ledger_20261216/lsst_29_dec_validation_gqx82wxx/model_settings.tsv) come from the registered list. The research counts include named research comparisons using shared settings. Other shared variants, the majority class comparison and original benchmarks remain separate.
- The [view settings](file:///Volumes/seagate/papers_ledger_20261216/lsst_29_dec_validation_gqx82wxx/views.tsv) include the source and restrictions. Match `comparison_list` in the model file to the [reasons and missing inputs](file:///Volumes/seagate/papers_ledger_20261216/lsst_29_dec_validation_gqx82wxx/comparisons.tsv). See [counts by preprocessing option](file:///Volumes/seagate/papers_ledger_20261216/lsst_29_dec_validation_gqx82wxx/counts.tsv) and the [independent comparison](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst142pairsa.log). The counts are conditional alternatives. Do not add them to estimate jobs.
- [Seven view entries and six model entries](../PAPER2_DATASETS/lsst_step3.md#limits-for-step-4) need source material, different training or a separate comparison. Mantis v1 lacks an eligible validation pair. Check exposure to LSST objects during pretraining for every encoder and conversion. Keep spectroscopic redshift, FreshPRINCE and batch-dependent TimesNet in their original comparisons. Retain the HC1 and SVP-T restrictions for each input.

## Fitted vectors

**The number of features changed on real LSST inputs.** The [Mac check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst156widtha.log) read two existing diagnostic splits. Both came entirely from the training archive and used 2,445 training and 14 validation objects. The same supervised interval settings and seed produced the following counts.

| Diagnostic split | Training features | Validation features | Extraction seconds |
|---|---:|---:|---:|
| [Worker check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/inputs._kyuirf4/verified_input_0.json) | 12,102 | 12,102 | 65.90 |
| [Visit input check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/inputs._kyuirf4/verified_input_1.json) | 12,152 | 12,152 | 56.78 |

The [independent check](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac28/lsst156width.py) retained both counts and verified the ten requested fit identities for five Full default models on those two splits. Reversing the feature names for one input failed verification. These are extraction times only. No prediction model ran in this check. The split choices for production remain open.

Use [`initial.write_expected`](../tests/experiments/lsst/initial.py) on the independently reviewed request, before opening the saved plan. It returns the same task record and keys as `initial.reviewed` and writes the full specifications for `sweep-preview --expected`. Keep ordered validation IDs within the 2,459 training objects. Reserve all 2,466 archive test objects. Supply the approved fold memberships, settings, preprocessing, seeds and limits explicitly.

- Record each fitted vector’s feature count and digest of ordered names for the exact archive, split, view, seed, preprocessing and device. For a variable count the ledger reads `width="fitted"`. Check the training and validation counts separately. If a fold has one or two features, keep its score and hold selection until its separate addition is reviewed. The [additional tests](../tests/test_papers_sweep_lsst_widths.py) cover constructed folds with one or two features.
- After standalone validation, use the best compatible starting view for each agreed addition. Keep the model, settings, samples, fold, seed, preprocessing and metric fixed. Compare each addition separately in full. Context needs a vector without distance scaling, context or avocado. Check the names, order and actual values separately. A matching name alone cannot verify a value.
- [The ledger](../tests/experiments/papers/sweep_inventory.py) checks both standalone fits. At selection it also calls `initial.require_pairs` and reconstructs the expected additions from the starting fits. An omitted request or a missing fold holds selection. [Registered tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst150review.log) · 149 tests passed in 94.23 seconds. The [preview and worker checks](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst152preview.log) passed 192 tests in 55.18 seconds, including a check that wider additions appear in the total. The two test sets overlap.

## Full image encoders

I checked the public checkpoints against the revisions and SHA256 values in [the LSST encoder definitions](../tests/experiments/lsst/view_embeddings.py). I read the complete files without keeping a local copy. The times below cover reading and verifying bytes on the Mac. They give no estimate of inference time.

- [TiViT-H](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/blob/1c2b8495b28150b8a4922ee1c8edee224c284c0c/model.safetensors) · [3,944,552,236 bytes matched in 131.69 seconds](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst143streama.log).
- [TiConvNeXt](https://huggingface.co/laion/CLIP-convnext_xxlarge-laion2B-s34B-b82K-augreg/blob/51633fd7e056b2fbac1f83e5579a916baa88b90f/open_clip_pytorch_model.bin) · [4,802,571,739 bytes matched in 174.54 seconds](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst146stream.log).

[The parameter names and dimensions](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/lsst144metaa.log) matched the 519 TiViT-H parameters and 376 TiConvNeXt parameters KIRBy expects. The extra TiViT-H entry supplies position IDs. TiViT-H layer 14 of 32 provides 1,280 features per band. Block 15 of 40 provides 1,536 features per band for TiConvNeXt. The [full encoder checks](../PAPER2_DATASETS/lsst_handoff.md#first-comparison) still need real outputs, memory and timing with the deployed files.

## What remains before release

Follow the [five shared instructions](../PAPER2_DATASETS/before_the_sweep.md#what-to-send-to-the-ledger-chat) for both tasks. No server action is authorised by the handoff.

1. Check the current jobs, claims, saved fits and code. The December run report predates this handoff. Use a separate checkout. Verify file digests, dependencies, sample order, splits and caches before the first server fit. Reuse unchanged results only.
2. Once the inputs and settings are approved, run an [isolated worker](../tests/slurm_scripts/runbook/PAPERS.md#check-one-initial-model-fit) on ARC CPU and verify any CUDA work interactively on HTC. Use a complete input, check elapsed time and memory and verify the saved predictions. Repeat a failed check after fixing it.
3. Keep `open.model_sweep` closed. Use approved `model_sweep.TASK` entries only. Inspect `extend --all --dry-run` before any authorised `extend --all`. Preserve the earlier LSST fit keys and current vector tasks.
4. Match `sweep-report TASK` to the independent `initial.reviewed` record and every intended key. Check `--needs` and `--pairs`. Verify the deployed settings with one isolated fit. Resolve missing and unexpected fits.
5. [Preview the entire shared sweep](../tests/slurm_scripts/runbook/PAPERS.md#preview-the-initial-fits-together), including the expected requests and inventory. Keep T held. Read the first authorised result through the worker, audit and report. Return validation scores, seconds, omissions and failures to [Step 5](../PAPER2_DATASETS/step5.md). Hybrid searches stay closed.
