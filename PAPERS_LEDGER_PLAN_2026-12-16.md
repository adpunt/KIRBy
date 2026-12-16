# Papers 2 and 3 ledger plan · 16 December 2026

**Stop after writing the plan.** Implementation, smoke tests and submissions await Adelaide’s request.

> “each prediction task requires its own search + whole process”

## What counts as complete

- [ ] List every dataset and prediction task from the [Paper 2 outline](PAPER_2_OUTLINE.md) and [Paper 3 outline](PAPER_3_OUTLINE.md).
- [ ] Match every applicable experiment and decided setting to the ledger plan, worker, saved result and paper comparison.
- [ ] Check the prediction task throughout label selection, folds, searches, blueprints, downstream models, results and completion checks.
- [ ] Test a dataset with multiple prediction tasks. Finishing one prediction task must leave every other prediction task available for the full process.
- [ ] Repeat the check after a worker restart. A result for another prediction task or fold must never count as complete.
- [ ] Report dataset counts and prediction task counts separately. Check overlap between papers before counting searches.

Counts to verify against the outlines and ledger, with server coverage still unchecked

- Paper 2 has an initial count of 39 vector prediction tasks.
- Check the 30 main Paper 3 prediction tasks against the Paper 2 list, including 3 QM9 properties and both Adams prediction tasks.
- Check 30 MoleculeACE targets separately from the main Paper 3 prediction tasks.
- Check 7 per-series prediction tasks and 22 per-time-step prediction tasks in both original and transformed form.

## Before changes

- [ ] Read and report finished results first. Check the cliff classifier sweep and saved results by target, including combined training.
- [ ] Check the [Paper 3 handoff](PAPER3_IMPLEMENTATION/07_progress.md) and [per-series and per-time-step progress](S_AND_T_IMPLEMENTATION/07_progress.md) for work in progress.
- [ ] Leave reduced search, cutoff investigations and unfinished cliff settings with the chats handling each question.
- [ ] Flag the check requiring 2 models to the reduced search chat. Factor Xa and Mpro need checking with all 3 models each.
- [ ] Coordinate with the Paper 3 implementation chat before changing experiment code. Preserve [all search caches](PAPER3_IMPLEMENTATION/ARC_SEARCH_LOCATIONS.md).

## Paper 2 vector prediction tasks

Check vector prediction tasks independently of pretraining and sequence experiments. The order below gives no new queue priorities.

- [ ] Compare the outline with `plan.py` and `worker.py` for `c03`, blueprint transfer, the CGR comparison after `b10`, MODNet feature scores and hybrid features.
- [ ] Check the scaffold hybrid and both shared vector experiments. Keep the generator scoring comparison and trastuzumab enrichment separate until confirmed.
- [ ] Check `c02` metrics and mutation counts, `c04` coverage, `c16` budgets, `c21` without augmentation and held-out results in `s03`.
- [ ] Trace `meta_learner_own_hybrids.py` and `meta_learner_summary.py` through the worker, comparison and `c11`.
- [ ] Check all candidate models, the minimum of 500 samples, feasibility of 5 inner folds and selection of exactly 5 models.
- [ ] Show Adelaide the `c02` scores and hours per prediction task before selection for the meta learner.

## Paper 2 pretraining

- [ ] Compare the [pretraining handoff](PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md) with each worker input and output for 11 prediction tasks, 4 objectives and 5 folds.
- [ ] Check exclusions across all 11 prediction tasks before building either molecule list. Verify the lists of 2,084,472 molecules and 11,000,000 molecules separately.
- [ ] Trace pActivity labels from source to training. Check which objectives can use a list containing only SMILES.
- [ ] Check the search without `mordred`, `graph_kernel` and `dimenetpp` against the intended prediction tasks.
- [ ] Check saved selections, checkpoints, memory, disk space and restarts. Compare training from scratch with published checkpoints where specified.
- [ ] Verify which comparisons require scores before and after further training. Leave open settings for Adelaide.

## Paper 3 and the noise review

- [ ] Verify every experiment against the outline and [noise grid](PAPER_3_NOISE_EXPERIMENTS.md). Check `mmpdb` and `grouped_flip` on the server.
- [ ] Identify earlier results computed with a strict cliff cutoff. Recompute affected results with equality included while preserving searches.
- [ ] Check distances in `s01` and `s02`, coefficients in `s05`, budgets in `s08`, timing of `s09` and weights in `s10`.
- [ ] Check all 5 hybrids and supporting single representations. Check recovery after missing results arrive.
- [ ] Verify applicable noise conditions, levels, repetitions and controls for each prediction task. Distinguish failures from inapplicable conditions.
- [ ] Check the standard cleanup run before the variant cleanups run. Check Adelaide’s selections before running variants.
- [ ] Verify fold 0 comes first for hERG Ki, Caco-2, QM9 gap and LogD. Keep folds 1 to 4 at the back of the queue.
- [ ] Test the order through both general workers and workers requesting a particular step. Check other work remains available during review.
- [ ] Check `check_noise.py` and `review_fold0.py` against the [fold 0 walkthrough](NOISE_GRID_CUT_WALKTHROUGH.md) and [remaining evidence needed](NOISE_GRID_MORE_DATA_NEEDED.md).
- [ ] Require current fold 0 results for every expected comparison. Compare treated and untreated scores on identical damaged labels in each prediction task’s own metric.
- [ ] Show gains separately by experiment, noise condition, noise level and setting. Report spread across refits separately.
- [ ] Stop for Adelaide’s cuts before changing the grid for later folds.

## Paper 2 per-series and per-time-step prediction tasks

- [ ] Read the existing `f41` server results first. Report model scores and hours separately for sequence classification and sequence labelling.
- [ ] Plan separate framework experiments for importance methods, including applicable vector methods at each time step. Keep framework experiments outside the main search.
- [ ] Compare fast tier and full model lists, configurations and internal evaluators separately for each task type. Check inner folds for FI2010 and LOBench.
- [ ] Present each candidate with a measurement or “not measured” and one recommendation per open setting. Stop for Adelaide’s choices.
- [ ] Add each prediction task only after Adelaide finalizes the dataset and settings. Dataset-specific views and models remain outside this work.

## Before any submission

- [ ] Check each step through the actual ledger and worker in a separate run folder. Keep normal settings and existing search caches.
- [ ] Check holds, failed units, retries, restarts and the limit of 4 attempts per unit. Check `see_every_kind.py` includes the meta learner and loads ledger state.
- [ ] Record skipped checks and timeouts separately from passes. Time-box local checks to a few minutes each, one heavy job at a time.
- [ ] Give Adelaide server smoke commands following the [server runbook](tests/slurm_scripts/runbook/SERVER_ENVIRONMENT.md). Include server-only checks and both known Mac LightGBM crashes.
- [ ] Inspect saved results and failed unit logs. Repeat failed checks after fixes. Only Adelaide runs server commands.
- [ ] After smoke checks pass, use current `queue_ledgers.py check` or `where_to_submit.sh` output to choose partitions and wall times.
- [ ] Preserve queue priorities unless Adelaide approves a change. Use `extend --all` for an existing ledger.
- [ ] Report units by step, causes of failures, waiting jobs by partition and unusual scores in each prediction task’s metric.
