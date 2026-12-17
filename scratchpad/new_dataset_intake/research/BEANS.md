# BEANS "bats" (Egyptian fruit bat individual ID): published results, feature transforms, and 250 kHz issues

The highest published accuracy on the BEANS bats test split is 0.816 (MetaPerch, frozen EfficientNet-B3 embeddings plus a prototype-learning probe, mean of 5 runs, arXiv 2607.14072, Table 3). Perch 2.0 with a prototypical probe reached 0.815 (arXiv 2508.04665, App. C Table 5).\[1\] Both beat your current best of 0.7515. That 0.7515 is correct: BirdMAE with attentive probing scores 75.15 ± 0.64 in Schwinger et al. 2025, Table 10.\[2\] The BEANS paper's best, VGGish at 0.743, is also correct (Table 2).\[3\]

## TL;DR
- **Verified and beaten.** BirdMAE attentive 0.7515 and VGGish 0.743 check out. Five published results are higher:
  - MetaPerch: 0.816
  - Perch 2.0, peak-select, prototype probe: 0.815
  - Perch 2.0, random-window, prototype probe: 0.804 (MetaPerch's re-trained baseline also reports 0.804)
  - Perch 2.0, peak-select, linear probe: 0.774
  - BioLingual, fine-tuned: 0.766

  All of these use 32–48 kHz front-ends or fine-tuning. Most 16 kHz frozen encoders with a last-layer linear probe score 0.57–0.72.

  Two more also beat 0.7515, but they come from single runs of 16 kHz speech models with a time-weighted-average probe on their best layer: XEUS at 0.77 and WavLM at 0.76 (Cauzinille et al., DCASE 2025, Table 2).
- **Bandwidth is the biggest lever.** On this task the main problem is the input bandwidth, not the encoder. BEANS stores bats at 250 kHz (`datasets.yml`: `sample_rate: 250000`, `max_duration: 5`).\[4\] Every pretrained encoder throws away everything above 8, 16 or 24 kHz.
  - Time-expansion (slowing 250 kHz audio down into the 0–8 kHz band) added +6.8 to +14.9 accuracy points over plain resampling for every one of nine encoders (Sarkar et al. 2026, arXiv 2604.27936, Table 3).\[5\]
  - Cauzinille et al. 2025 (Sec. 4.3) found the opposite. Pitch-shifting or time-stretching the 250 kHz audio down to 16 kHz "lowers the probe's accuracy, regardless of the model's layer used."
  - On balance, time-expanded and multi-band embeddings are still the most promising "views" to add, but test them yourself.
- **Probe and protocol move the number as much as the model does.** The same Perch 1.0 embeddings score 0.718, 0.605 or 0.535 under three different papers' linear-probe setups. Attentive or multi-layer probes add roughly 10–20 points to self-supervised transformers. Fix one probe protocol across all views, or feature-set comparisons won't mean much.

## Key Findings

### 1. Dataset and split facts
- **Source.** Prat, Taub, Pratt & Yovel, *Scientific Data* 4:170143 (2017). It contains 293,238 WAV files (250 kHz, 16-bit) recorded in lab colonies over more than a year, with emitter, addressee and context annotations.\[6\]\[7\]
- **How BEANS subsets it** (BEANS paper Sec. 3): "We used the preprocessed dataset consisting of individual calls of up to a few seconds long. The target label is the emitter ID (individual)."\[3\]
  - **Labels** (`datasets.yml` in github.com/earthspecies/beans): 10 emitter IDs `[111, 210, 211, 215, 216, 220, 226, 228, 230, 231]`, `num_labels: 10`. Calls are padded or truncated to `max_duration: 5` s.\[4\]
  - **Split:** 6000/2000/2000 (Table 1).\[3\]
  - **Call lengths:** median 1.45 s, std 1.08 s, about 313 min in total (Sarkar et al. 2026, Table 1).\[5\]
- **Not found or not verified:**
  - How the 10 bats and 10,000 calls were chosen. *Inferred, not confirmed:* a third-party Hugging Face mirror describes a "10k" set with 1,000 calls per class, which fits a balanced design.\[8\]
  - The BEANS paper states "stratified random 6:2:2" explicitly only for watkins, dogs and humbugdb.\[3\] I could not find the `random_state=42` line in the bats preprocessing script; my code search only reached `datasets.yml`, `README.md` and `run_benchmark.py`. Treat that detail as unverified.
- **Who confirms the official split:**
  - Explicitly: Miron et al. ("For BEANS we follow the official train/validation/test splits"), Miron et al. 2026 multi-layer probing ("we use the official splits"),\[9\] Sarkar et al. 2026 ("We follow the protocols defined in BEANS"), Cauzinille et al. 2025 ("fixed dataset splits provided in the BEANS benchmark"), and AVES and BioLingual, which follow BEANS settings.\[5\]\[10\]
  - Implicitly: Schwinger et al. (Table 2 lists 6000/2000/2000),\[2\] and Perch 2.0 and MetaPerch ("Each dataset is divided into train, validation, and test data. We use the train data").\[1\]
- **Caveat on Google's results.** Perch 2.0 and MetaPerch used the *training splits* of the BEANS classification tasks during model selection (Perch 2.0 Table 2; MetaPerch Sec. 3.4).\[1\]\[11\] That is not test leakage, but their checkpoints were chosen partly on bats-train transfer.

### 2. Results table (bats test accuracy)

| Model | Acc. | Probe / protocol | Sample rate seen by model | Paper + table | Code | Official BEANS split? |
|---|---|---|---|---|---|---|
| MetaPerch (EffNet-B3 + metadata auxiliary losses) | **0.816** (±0.003, 5 runs) | frozen; prototype-learning probe | 32 kHz, mel 60 Hz–16 kHz | arXiv 2607.14072, Tables 3 / A4\[11\] | github google-research/perch (metaperch) | implied yes |
| Perch 2.0, peak-select | 0.815 | frozen; prototypical probe | 32 kHz | arXiv 2508.04665, App. C Table 5\[1\] | google-research/perch | implied yes |
| Perch 2.0, random window | 0.804 | frozen; prototypical probe | 32 kHz | same\[1\] | same | implied yes |
| BioBaseline (MetaPerch baseline) | 0.804 (±0.023) | frozen; prototype probe | 32 kHz | arXiv 2607.14072, Table A4\[11\] | — | implied yes |
| Perch 2.0, peak-select | 0.774 | frozen; linear probe | 32 kHz | arXiv 2508.04665, Table 5\[1\] | same | implied yes |
| BioLingual (HTS-AT CLAP) | 0.766 | full fine-tune | 48 kHz (per Schwinger, Table 4) | arXiv 2308.04978, Table 3 | github david-rx/BioLingual | yes (BEANS protocol)\[12\] |
| Perch 2.0, random window | 0.766 | frozen; linear probe | 32 kHz | arXiv 2508.04665, Table 5\[1\] | — | implied yes |
| Perch 2.0, Phase I | 0.764 | frozen; linear probe | 32 kHz | same\[1\] | — | implied yes |
| CLAP-LAION | 0.753 | full fine-tune | 48 kHz | arXiv 2308.04978, Table 3 | — | yes\[12\] |
| BirdMAE-L | 0.7515 (±0.64 pts) | frozen; attentive probe on patch tokens | 32 kHz | arXiv 2508.01277, Table 10 | DBD-research-group/BioFoundation | yes (Table 2: 6000/2000/2000)\[2\] |
| AVES-bio (HuBERT) | 0.748 | full fine-tune (CNN front-end frozen) | 16 kHz | arXiv 2210.14493, Table 2 | earthspecies/aves | yes\[12\]\[13\] |
| BEATs-NLM (NatureLM encoder) | 0.7475 (±2.05 pts) | frozen; attentive probe | 16 kHz | arXiv 2508.01277, Table 10\[2\] | — | yes |
| VGGish | 0.743 | full fine-tune | 16 kHz | arXiv 2210.12300, Table 2 | earthspecies/beans | yes\[3\]\[12\] |
| BEATs-NLM + time-expansion | 0.7405 | frozen; linear head on time-mean final layer | 16 kHz after 15.6× time-expansion | arXiv 2604.27936, Table 3 | earthspecies/multiband-audio | yes\[5\] |
| BirdNET + time-expansion | 0.740 | same | 48 kHz after time-expansion | same | same | yes\[5\] |
| BEATs-All, BEATs-Bio + TE | 0.737, 0.7335 | same | 16 kHz TE | same | same | yes\[5\] |
| BEATs (AudioSet SSL) | 0.7327 | frozen; attentive | 16 kHz | arXiv 2508.01277, Table 10\[2\] | — | yes |
| vggish-s (supervised topline) | 0.723 | fine-tune | 16 kHz | arXiv 2210.14493, Table 2\[13\] | — | yes |
| SVM on 80-d MFCC stats | 0.720 | classic | native (BEANS) | arXiv 2210.12300, Table 2 | earthspecies/beans | yes\[3\] |
| NatureBEATs | 0.720 | frozen; linear, time-mean final layer | 16 kHz | arXiv 2508.11845, Table 8 | earthspecies/avex | yes\[10\] |
| Perch 1.0 | 0.718 | frozen; linear | 32 kHz | arXiv 2508.04665, Table 5\[1\] | — | implied |
| BirdNET (baseband) | 0.706 / 0.702 | frozen; linear | 48 kHz (0–24 kHz) | arXiv 2508.11845, Table 8 / arXiv 2604.27936, Table 3 | — | yes\[5\]\[10\] |
| BEATs (pretrained) | 0.705 | frozen; linear | 16 kHz | arXiv 2508.11845, Table 8 | — | yes\[10\] |
| sl-BEATs-bio / sl-BEATs-all | 0.696 / 0.681 | frozen; linear | 16 kHz | same | avex | yes\[10\] |
| XGBoost on MFCC stats | 0.692 | classic | native | arXiv 2210.12300, Table 2 | beans | yes\[3\] |
| BirdAVES (attentive) | 0.6847 | frozen; attentive | 16 kHz | arXiv 2508.01277, Table 10\[2\] | — | yes |
| EAT (attentive) / AVES (attentive) / AudioMAE (attentive) | 0.6782 / 0.6777 / 0.6702 | frozen; attentive | 16 kHz | same\[2\] | — | yes |
| GBDT on MFCC stats / LR on MFCC stats | 0.674 / 0.661 | classic | native | arXiv 2210.12300, Table 2 | beans | yes\[3\] |
| BioLingual (attentive) | 0.6653 | frozen; attentive | 48 kHz | arXiv 2508.01277, Table 10\[2\] | — | yes |
| ConvNeXt-BS (linear) | 0.6475 | frozen; linear | 32 kHz | same\[2\] | — | yes |
| ProtoCLR (attentive / linear) | 0.6402 / 0.6362 | frozen | 32 kHz (Table 4; Table 12 lists 16k) | same\[2\] | — | yes |
| EffNetB0-all / -bio / -AS | 0.649 / 0.633 / 0.566 | frozen; linear | 16 kHz | arXiv 2508.11845, Table 8 | avex | yes\[10\] |
| EAT variants (base pre / SFT / AS / bio / all) | 0.635 / 0.654 / 0.654 / 0.639 / 0.655 | frozen; linear | 16 kHz | same | — | yes\[10\] |
| BEATs (SFT) | 0.639 | frozen; linear | 16 kHz | same | — | yes\[10\] |
| SurfPerch | 0.622 (Miron) / ~0.558 (Schwinger, OCR-garbled) | frozen; linear | 32 kHz | arXiv 2508.11845, Table 8; arXiv 2508.01277, Table 10 | — | yes\[10\] |
| BirdMAE (linear) | 0.6003 | frozen; linear, CLS | 32 kHz | arXiv 2508.01277, Table 10\[2\] | — | yes |
| Perch 1.0 (other protocols) | 0.605 / 0.535 | frozen; linear | 32 kHz | arXiv 2508.11845, Table 8; arXiv 2508.01277, Table 10 | — | yes\[10\] |
| BEATs / BEATs-NLM / EAT (linear) | 0.5757 / 0.5750 / 0.5678 | frozen; linear | 16 kHz | arXiv 2508.01277, Table 10\[2\] | — | yes |
| ResNet-50 pretrained / ResNet-152 pretrained / ResNet-18 pretrained | 0.560 / 0.544 / 0.532 | fine-tune, ImageNet init | native mel | arXiv 2210.12300, Table 2\[13\] | beans | yes\[12\] |
| ResNet-50 / ResNet-152 / ResNet-18 from scratch | 0.548 / 0.483 / 0.443 | trained from scratch | native mel | same\[13\] | beans | yes\[12\] |
| BioLingual (linear) / BirdAVES (linear) / AVES (linear) / AudioMAE (linear) | 0.542 / 0.4895 / 0.4677 / 0.456 | frozen; linear | 16–48 kHz | arXiv 2508.01277, Table 10\[2\] | — | yes |
| Decision tree on MFCC stats | 0.474 | classic | native | arXiv 2210.12300, Table 2\[13\] | beans | yes |

**Not found** (no published per-task bats accuracy on this split):
- NatureLM-audio zero-shot / BEANS-Zero: Perch 2.0 Table 5 lists "–" for bats,\[1\] and BioLingual excludes individual-ID tasks from zero-shot.\[12\]
- animal2vec: no public XC checkpoint (Schwinger et al., Sec. 5.1).\[2\]
- Wavelet or scattering transforms.
- The per-task number for Miron et al. 2026 multi-layer attentive probing (arXiv 2605.10494): only benchmark-averaged figures are given.\[9\]

**Found but not in the table above: HuBERT, WavLM and XEUS speech models.** Cauzinille et al., DCASE 2025 (arXiv 2509.04166), Table 2, report bats accuracy for the best layer, with audio at 16 kHz:

| Model | Time-averaged linear probe (T-A) | Time-weighted averaging (T-WA) |
|---|---|---|
| HuBERT | 0.62 | 0.74 |
| WavLM | 0.68 | 0.76 |
| XEUS | 0.73 | 0.77 |

These are single runs: "each training was performed once, from fixed dataset splits provided in the BEANS benchmark."

### 3. Transforms table

| Transform | Settings | n features | Source | Measured effect on bats |
|---|---|---|---|---|
| MFCC + summary statistics (BEANS baseline) | 20 MFCCs from power mel-spectrogram; FFT window 50 ms, hop 10 ms; mean, std, min, max over time. *Inferred:* 12,500 / 2,500 samples at 250 kHz. n_mels not stated. | 80 | BEANS Sec. 4.1; code in `beans/datasets.py` (`feature_type`) | SVM 0.720, XGBoost 0.692, GBDT 0.674, LR 0.661, DT 0.474 (Table 2).\[3\]\[13\] The SVM on 80-d MFCC beats every fine-tuned ResNet. |
| Power mel-spectrogram (BEANS CNN input) | torchaudio, "same parameters as above" (50 / 10 ms) | 2-D | BEANS Sec. 4.1 | ResNets 0.443–0.560\[3\]\[13\] |
| Frame-level MFCC (Prat et al. 2016) | 64 MFCCs, 20 ms window, 19 ms overlap (1 ms hop), voiced segments only, per-channel mean subtraction; GMM-UBM classifier with 16 components | 64 per frame (sequence) | Prat, Taub & Yovel, *Sci. Rep.* 6:39419 (2016), Methods | Balanced accuracy 71% for 7 females (chance 14%); 56% for 15 bats. Not on the BEANS split.\[14\]\[15\] |
| VGGish log-mel | resampled to 16 kHz (0–8 kHz) | 128-d embedding | BEANS Sec. 4.1 | 0.743 (fine-tuned) |
| BEATs / EAT / NatureLM front-end | 16 kHz; n_fft 512, hop 160, 128 mel bins, 20 Hz–8 kHz | 768-d | Schwinger, Table 12\[2\] | see results table |
| BirdMAE / ConvNeXt-BS | 32 kHz; n_fft 1024, hop 320, 128 mel bins, ~20 Hz–16 kHz | 1024 / 768 | Schwinger, Table 12 | 0.7515 attentive / 0.6475 linear\[2\] |
| Perch 2.0 | 32 kHz, 5 s; window 20 ms, hop 10 ms, FFT 1024, 128 mel bins, 60 Hz–16 kHz, log magnitude | 1536 (mean of a 5×3×1536 spatial embedding) | Perch 2.0, Sec. 2.2 and App. A.2 | 0.766–0.815\[1\] |
| BirdNET | 48 kHz, 3 s; dual mel (0–3 kHz and 0.5–15 kHz, 96 bins each) | 1024 | Schwinger, Sec. 4.2\[2\] | 0.702–0.706\[2\] |
| Raw waveform (AVES / HuBERT) | 16 kHz, 50 frames/s, mean-pooled | 768 | AVES Sec. 2.2 | 0.748 fine-tuned;\[13\] 0.468 linear (Schwinger) |
| Time-expansion | slow 250 kHz audio about 15.6× so 0–125 kHz maps onto 0–8 kHz, then feed a 16 kHz model | model dim | Sarkar et al. 2026, Sec. 3.2 | +6.8 to +14.9 points over baseband for all nine encoders (Table 3)\[5\] |
| Multi-band heterodyne fusion | 16 bands of 8 kHz each; band-pass, multiply by cos(2πf_b t), low-pass, resample to 16 kHz; time-mean per band; fuse by mean-pool, gated, MoE, hybrid or self-attention | B × D before fusion | Sarkar et al. 2026, Sec. 2 | MoE fusion beats baseband but loses to time-expansion on bats (e.g. EffNet-All BB 0.6085, MoE 0.6915, TE 0.7025)\[5\] |
| Spectral entropy and flux | used only as gating inputs (HYB fusion) | — | Sarkar et al. 2026 | HYB fusion was worst (0.44–0.63)\[5\] |
| Spectral centroid, bandwidth, flatness, roll-off; F0, start/end/min/max frequency, slope, duration, inter-syllable interval | no settings published for this split | — | — | **Not found** for BEANS bats (see note below). |
| Wavelets / scattering | — | — | — | **Not found** |

**Note on hand-crafted contour features.** Egyptian fruit bat neuroethology work does use them. Maimon C. Rose's PhD dissertation ("Cortical representation of social communication in Egyptian fruit bats," UC Berkeley, Fall 2021, advisor Michael Yartsev) describes each call by "fundamental frequency (F0), aperiodicity, loudness (RMS), power spectral centroid (centroid), and Wiener entropy," plus call length. It reports no identification accuracy on BEANS.

**Which layer and pooling the reported numbers use:**
- **Schwinger et al.:** the linear probe uses the CLS token for transformers or global average pooling for CNNs. The attentive probe feeds the last layer's patch tokens into a trainable multi-head attention layer, then a linear layer.\[2\]
- **Miron et al.:** time-averaged final layer, with classification heads excluded.\[10\]
- **Sarkar et al.:** final encoder layer, time-mean.\[5\]
- **Miron et al. 2026:** for multi-layer probing, the last layer of each block (11 layers for BEATs and AVES, 10 for EAT, 15 for EfficientNet) is combined with softmax-learned weights. EAT works better taken from `attn_out`.\[9\]

## 250 kHz-specific issues
- **How BEANS handles bats.** `datasets.yml` keeps bats at native 250 kHz, and classic and ResNet baselines run on that. Only VGGish is downsampled ("We downsampled the input to 16kHz for VGGish", Sec. 4.1).\[3\] AVES is also resampled to 16 kHz (AVES Sec. 3.2).\[13\] Foundation-model papers resample to each model's native rate (Schwinger et al. Sec. 5.1: "the audio data is resampled to the specific sampling rate used during the model's training").\[2\]
- **What each model's Nyquist limit keeps.**
  - 16 kHz models keep ≤8 kHz: AVES, BEATs, EAT, AudioMAE, VGGish, NatureLM.\[2\]\[5\]
  - 22.05 kHz keeps ≤11 kHz: ViT-INS.\[2\]
  - 32 kHz keeps ≤16 kHz: BirdMAE, Perch, ConvNeXt-BS, ProtoCLR.\[2\]
  - 48 kHz keeps ≤24 kHz: BirdNET, BioLingual.\[2\]
  - Schwinger, Table 12 lists the mel ceilings: BEATs 8k, BirdMAE 16k, Perch 10k.\[2\]
  - Only 0–8 kHz out of a 0–125 kHz band survives at 16 kHz.\[5\]
- **Where the signal lives.**
  - Adult Egyptian fruit bat social calls are "broad-band multi-harmonic syllables" shown on 0–60 kHz spectrograms (Prat et al. 2016, Fig. 1).\[15\]
  - Adult F0 is roughly 0.2–1.2 kHz, and newborn pup isolation calls are about 8–15 kHz. Source: Prat, Azoulay, Dor & Yovel, *PLOS Biol* 15(10):e2002556 (31 Oct 2017). The search-result text of that paper gives "ca. 8–15 kHz" and "ca. 0.2–1.2 kHz", but the full text I could load cuts off at "high (ca. …". The paper elsewhere defines low-F0 calls as "lower than 250 Hz". Treat the 8–15 kHz figure as only partly verified.
  - So F0 survives any resampling, but most harmonics above 8–24 kHz are lost.
  - Evidence that the lost band carries identity: time-expansion lifts EffNet-All from 0.6085 to 0.7025, and BirdNET's 24 kHz baseband (0.702) beats every 16 kHz baseband (0.5075–0.6545) (Sarkar Table 3).\[5\]
  - Perch 2.0 removed all bat recordings from training "as their vocalizations cannot be represented using the spectrogram parameters we selected" (Sec. 2.1), yet still scores best.\[1\] This suggests individual-ID cues below 16 kHz are enough for strong probes.
  - Echolocation clicks are lingual and were filtered out of Prat's social-call analyses.\[15\]
- **Time-expansion trick: the evidence conflicts.**
  - *For:* Sarkar et al. 2026 used a 15.6× slow-down. Time-expansion beat multi-band fusion on bats for every model, while it *hurt* dogs and CBI. The authors attribute this to near-orthogonal time-expansion embeddings (Sec. 4.2). Cost: inputs become 15.6× longer.
  - *Against:* Cauzinille et al. 2025 (Sec. 4.3) tested something similar on the same split with speech models. Pitch-shifting bat audio down to 16 kHz by factors of 0.125, 0.25 and 0.5 "lowers the probe's accuracy, regardless of the model's layer used." They also report that "time-stretching as well as pitch-shifting the original 250 kHz samples… adding high-frequency information from ranges above 8 kHz did not improve performance either."

## Feature-set comparisons with the same model or data
- **Probe type (Schwinger Table 10, same frozen encoder):**

| Encoder | Linear | Attentive | Gain |
|---|---|---|---|
| BirdMAE | 0.600 | 0.7515 | +15.1\[2\] |
| BEATs | 0.576 | 0.733 | +15.7\[2\] |
| AVES | 0.468 | 0.678 | +21.0\[2\] |
| AudioMAE | 0.456 | 0.670 | +21.4\[2\] |
| ProtoCLR | 0.636 | 0.640 | +0.4\[2\] |

  CNNs do not gain from attentive probing (ConvNeXt-BS, Table 8).\[2\]
- **Probe type (Perch 2.0):** prototypical vs linear probe on the same embeddings: 0.815 vs 0.774 (+4.1) and 0.804 vs 0.766.\[1\]
- **Input view (Sarkar Table 3, nine encoders, same linear head):** time-expansion beats baseband by +6.8 to +14.9 points. The best fusion (MoE) beats baseband by 0 to +9.5. Mean-pool and hybrid fusion fall *below* baseband (e.g. EAT-All 0.5075 → 0.293).\[5\]
- **Layer:**
  - Miron et al., ICASSP 2026 (arXiv 2605.10494), Sec. 4: "For all transformer models the gains when using 'All' multi-layer probing are around 0.08 (accuracy) for BEANS classification." For EfficientNet, all-layer probing "increased performance in accuracy by 0.09." These runs trained for 50 epochs, versus 900 in the earlier "What Matters" study (arXiv 2508.11845).
  - For bat ID, "the lower layers are more important" (Fig. 3). No bats-only numbers are given.
- **Pretraining data (same EfficientNet-B0, linear probe, Miron Table 8):** AudioSet 0.566, bio 0.633, all 0.649. For EAT SSL: AS 0.654, bio 0.639, all 0.655.\[10\]
- **Classic vs deep on identical BEANS settings:** 80-d MFCC + SVM (0.720) beats ImageNet ResNets on mel (≤0.560) and nearly matches VGGish (0.743).\[3\]\[13\]

## Recommendations
1. **Views to build first:**
   - Perch 2.0 mean embedding (1536-d, 32 kHz) with a prototype or linear probe.
   - BirdMAE patch tokens with an attentive probe.
   - BEATs-NLM or BEATs on 15.6× time-expanded audio.
   - The 80-d BEANS MFCC-stats view as a cheap baseline that is hard to beat.
2. **Add the high-band views** that resampling discards: time-expanded embeddings, per-band multi-band embeddings, and MFCC or mel computed at native 250 kHz across 0–60 kHz. Here the published evidence points to real, unexploited gains.
3. **Standardise one probe protocol.** Report both linear and attentive or prototype probes, with multiple seeds. Published cross-paper spreads of 10–18 points for the same model (Perch 1.0: 0.535–0.718) are larger than most model differences.
4. **Hand-crafted contour features** (F0, harmonic structure, duration, inter-syllable gaps) are untested on this split. They are a gap worth filling, not an established view.

## Caveats
- Schwinger Table 10 values come from OCR-garbled PDF text. BirdMAE 75.15 and BEATs-NLM 74.75 are clearly legible, but the SurfPerch and ViT-INS entries are ambiguous.
- MetaPerch is a July 2026 preprint and has not been peer-reviewed.\[11\]
- The MetaPerch and Perch 2.0 results are means of 5 runs or single runs, and their model selection used BEANS training splits.
- BioLingual's sample rate is taken from Schwinger Table 4 (48 kHz), not from the BioLingual paper.
- The BEANS bats sampling and split code (`random_state=42`) could not be retrieved, so the split procedure beyond 6000/2000/2000 is unverified here.

## Sources

1. [Perch 2.0: The Bittern Lesson for Bioacoustics](https://arxiv.org/html/2508.04665v2)
2. <https://arxiv.org/pdf/2508.01277>
3. [BEANS: The Benchmark of Animal Sounds](https://arxiv.org/pdf/2210.12300)
4. [beans/datasets.yml at main · earthspecies/beans](https://github.com/earthspecies/beans/blob/main/datasets.yml)
5. <https://arxiv.org/html/2604.27936v1>
6. [An annotated dataset of Egyptian fruit bat vocalizations across varying contexts and during vocal ontogeny](https://www.nature.com/articles/sdata2017143)
7. [An annotated dataset of Egyptian fruit bat vocalizations across varying contexts and during vocal ontogeny - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5625625)
8. [cgeorgiaw/animal-sounds · Datasets at Hugging Face](https://huggingface.co/datasets/cgeorgiaw/animal-sounds)
9. [Multi-layer attentive probing improves transfer of audio representations for bioacoustics](https://arxiv.org/html/2605.10494)
10. <https://arxiv.org/pdf/2508.11845>
11. [MetaPerch: Learning from metadata for bioacoustics foundation models](https://arxiv.org/pdf/2607.14072)
12. [Transferable Models for Bioacoustics with Human Language Supervision](https://arxiv.org/pdf/2308.04978)
13. <https://arxiv.org/pdf/2210.14493>
14. [Everyday bat vocalizations contain information about emitter, addressee, context, and behavior - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC5178335/)
15. [Everyday bat vocalizations contain information about emitter, addressee, context, and behavior - Scientific Reports](https://nature.com/articles/srep39419)
