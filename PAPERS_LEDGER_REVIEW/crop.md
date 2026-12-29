# UCR Crop · checks before the initial sweep

**29 December 2026 · training-only checks pending on ARC.** The Mac results below are from the [Step 3 records](../PAPER2_DATASETS/crop_step3.md). Neither task has entered the live ledger.

## First per-series fits

Start with `ucr_crop` sequences. Use `archive_train_unique_sequence` to keep all training and validation samples within the 7,200 samples of `Crop_TRAIN.txt`. Keep matching sequences together. The [earlier ARC run](../PAPER2_DATASETS/interactive.md#passed-on-server) used `unique_sequence` across all 24,000 samples. Preserve those results separately. The 10,000-sample limit on SVM and TabPFN cannot exclude a new training fold drawn from 7,200. Check TabPFN’s 500-feature limit separately.

Adelaide approved **10,800 seconds per initial fit**. Keep short interactive tests separate. Check each proposed key against its settings, inventory, device and worker files. Record the allocation, memory, ordered samples, checksums, elapsed seconds, readback and audit in the interactive checks. When every fit in a review uses the new split, the shared evidence reader needs only `Crop_TRAIN.txt`. The published test file must stay out of that review.

**Current limits.** No new sequence fit has a recorded ARC pass for the training-only split here. No switch or fit was opened. Keep the converted task, any unsupported model and any comparison without a matching starting fit visible for separate checks. Reuse unchanged results. Do not open hybrid searches.

## What the saved fits show

The sequence checks used a small QUANT fit with two trees. Grouping identical sequences left 19,101 training samples and 4,899 validation samples with no sequence in both. Each line uses the same validation samples.

| Input | Correct out of 4,899 | Accuracy | Seconds |
|---|---:|---:|---:|
| Original sequence | 3,013 | 0.6150 | 14.840 |
| First differences and validity | 2,289 | 0.4672 | 15.311 |
| Original sequence with both added | 2,893 | 0.5905 | 17.096 |
| Original sequence with recovery and availability | 2,916 | 0.5952 | 17.081 |

Adding first differences and validity corrected 585 predictions and lost 705. The separate conditional addition corrected 626 and lost 723. Both preserved the starting input and sample order. Small checks establish that the saved fits can be compared. Neither addition has been excluded.

The vector check used 21 features, a two-tree random forest and an individual split with 19,200 training and 4,800 validation samples. The fit took 16.91 seconds. The forest got 1,128 of 1,227 repeated sequences correct and 2,003 of 3,573 others correct. The overall 3,131 of 4,800 cannot rank the vector and sequence fits. Their validation samples differ.

## Which settings can run together?

The [list on Seagate](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ac28/ucr166coveragea/) compares compatibility only. No model, split or starting view has been chosen. Each count pairs one view setting with one downstream model setting, before folds and repetitions.

| Input | View settings | Compatible Full comparisons | Compatible research comparisons |
|---|---:|---:|---:|
| Sequences | 22 | 132 | 14,932 |
| Vectors | 111 | 444 | 4,773 |

- Sequence width rules exclude 160 research combinations. Keep the 53 source model settings separate.
- Eleven narrow settings span eight views. The 66 compatible Full and 7,420 research additions still need starting fits. Eighty research comparisons allow just one trajectory. Another 46 cannot fit the narrow view alone.
- Check the eight conditional additions separately. The current list lacks named starting views for uncertainty in the curve and in the state.
- For vectors, 28 widths depend on the training fold. Another 111 SVM and 85 TabPFN comparisons depend on the training sample count. Both example splits exceed 10,000 training samples. Another 26 TabPFN comparisons exceed 500 features.
- Preserve the archive comparison, duplicate-aware comparison and F41 separately. Check the missing weights, original satellite inputs, and why the local Catch22 fit classified 42 fewer samples correctly than F41 with the dataset owner.

## Evidence for interactive review

The checked Crop archive has SHA256 `398353dc4b4945156c6541ba29890ece52323cae4fa22192b45fd9c7c42ec74e`. The 41 Crop files matched. Three of 24 shared files differed at the check, covering the inventory, measurements and pairs. Check the exact versions, including the preview code, before using the archive on a server.

The [Mac readback](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ucr161proofa.log) checked stored predictions, input order, split, widths and paired fits without refitting. The [compatibility report](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ucr166coveragea.log) lists the restrictions. The [shared tests](file:///Volumes/seagate/papers_ledger_20261216/ledger_checks_20261224_1324/master26.teNTdglP/ucr163testsB.log) passed 203 checks. Only a reviewed server result for the exact inputs can support a Step 4 handoff.
