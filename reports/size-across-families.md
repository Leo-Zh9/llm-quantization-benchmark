# Does model size predict quantization loss?

The earlier [Qwen comparison](qwen-size-comparison.md) found a larger Q4_K_M accuracy drop at 2B than at 4B. The new 0.8B Qwen and two Granite 4.0 H checkpoints test how far that pattern extends. All five checkpoints use 516 frozen serial task items, T4 GPUs and llama.cpp b13350. Within each family, GGUF uploader and format names match, but the named formats do not guarantee identical tensor allocation or calibration. These are comparisons of specific checkpoints, not controlled parameter-count interventions.

## Q4_K_M results

| Checkpoint | Reference macro % | Q4 macro % | Delta pp | Lost/gained items | Q4 CUDA GiB (8k / 32k) | Q4 gen tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 0.8B | 63.61 | 54.86 | -8.75 | 88/41 | 0.65 / 0.95 | 229.7 |
| Qwen 2B | 76.32 | 69.72 | -6.60 | 71/32 | 1.35 / 1.66 | 98.7 |
| Qwen 4B (serial) | 92.71 | 92.22 | -0.49 | 16/13 | 2.92 / 3.70 | 60.0 |
| Granite 1B | 75.12 | 74.12 | -1.00 | 37/28 | 1.00 / 1.22 | 126.3 |
| Granite 3B (Micro) | 83.08 | 78.70 | -4.38 | 35/10 | 2.01 / 2.23 | 73.0 |

The 0.8B Qwen extends the earlier size pattern descriptively. Its tool accuracy alone falls 40 pp at Q4. Granite reverses the pattern: at Q4 the smaller checkpoint loses fewer macro points, even though its coding and reasoning each fall 7.5 pp.

| Q4 delta pp by suite | Coding | Math | Reasoning | Retrieval | Tools | Instructions |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 0.8B | -3.75 | -3.33 | -9.17 | 0.00 | -40.00 | +3.75 |
| Qwen 2B | -8.75 | -9.17 | -9.17 | 0.00 | -8.75 | -3.75 |
| Qwen 4B | +1.25 | -0.83 | -0.83 | 0.00 | +1.25 | -3.75 |
| Granite 1B | -7.50 | 0.00 | -7.50 | +2.78 | +1.25 | +5.00 |
| Granite 3B | -7.50 | -7.50 | -2.50 | 0.00 | -1.25 | -7.50 |

A paired, suite-stratified bootstrap uses 4,000 draws (seed 20261228), the same sampled item indices for both references and both quants in each contrast, and sorted bootstrap draws at zero-based ranks 100 and 3900 as a descriptive 95% interval. Macro accuracy weights the six suites equally.

| Smaller minus larger Q4 macro delta | Estimate pp | 95% interval pp |
|---|---:|---:|
| Qwen 0.8B − 2B | -2.15 | [-7.01, 2.78] |
| Qwen 2B − 4B | -6.11 | [-9.93, -2.43] |
| Qwen 0.8B − 4B | -8.26 | [-12.50, -4.10] |
| Granite 1B − 3B | +3.38 | [0.00, 6.92] |

The Granite reversal is a point-estimate counterexample, with an interval touching zero, and the Qwen 0.8B versus 2B difference is uncertain. These intervals reflect finite item selection, not inference repeat variability or variance over independent checkpoints. Gains and losses can cancel; retention is not a replacement for absolute accuracy.

## Practical memory comparisons

Granite 3B Q5_K_M reaches 83.40% macro accuracy at 2.32 / 2.53 GiB and 72.8 tok/s, versus Granite 1B BF16 at 75.12%, 2.89 / 3.10 GiB and 59.7 tok/s. Qwen 4B Q4_K_M likewise scores above Qwen 2B BF16 with lower CUDA buffer memory at both contexts. Compression can make a larger checkpoint preferable even if it has greater relative loss.

The 3B Granite Q5 score is slightly above its reference (83.08%); this is not proof that quantization improves capability. Memory is the reported CUDA buffer total, not system RAM, and the throughput benchmark is not end-to-end latency.

## Independent-family prediction

The [frozen protocol](independent-family-test.md) uses only six original serial checkpoints for training. Granite 3B and Liquid LFM2.5 1.2B are evaluated separately using the same fit; Qwen 0.8B and Granite 1B are excluded from training. The latter is a within-family extension, not a new independent family.

| Held-out checkpoint | Target | Format only MAE pp | + normalized KL | + disagreement |
|---|---|---:|---:|---:|
| Granite 3B | Lost reference passes (%) | 1.110 | 1.077 | 1.749 |
| Granite 3B | Macro delta (pp) | 1.042 | 1.040 | 1.047 |
| Liquid 1.2B | Lost reference passes (%) | 2.897 | 2.765 | 4.442 |
| Liquid 1.2B | Macro delta (pp) | 0.293 | 0.235 | 0.598 |

Normalized KL marginally improves the format-only mean on the two held-out checkpoints; normalized top-1 disagreement does not. Only three quant formats per checkpoint enter each MAE. KL is used within-model and normalized to Q8; absolute KL between different tokenizers is not assumed comparable.

Reference consensus improves item-level Brier score from 0.047894 to 0.045746 (4.48% relative reduction) on Granite and from 0.081145 to 0.079377 (2.18%) on Liquid. It worsens Granite tools/retrieval and Liquid reasoning/retrieval. The test supports a small incremental signal, not a universal predictive rule.

## Reproducibility

Run `python -m qrc.size_evidence` from the repository root. The script validates the [score-only dataset](../scores/README.md), checks fingerprints against the earlier public serial outcomes, reproduces the paired contrasts and reuses the frozen predictive code. It prints the individual held-out predictions and observed targets, MAE for both targets in every suite, and Brier score by suite and configuration. No raw responses from the four additional checkpoints are needed for these analyses; those private responses cannot be independently regraded from the published data. The original responses and earlier reports remain unchanged. See [related work](related-work.md) and the [controlled recipe plan](controlled-recipe-plan.md) for the next step toward separating calibration and precision effects.
