# Gemma 4 E2B vs E4B

Two Gemma 4 instruction checkpoints, four matching GGUF formats per checkpoint, from the same uploader. Both use the frozen serial six-suite evaluation, llama.cpp b13350 and Tesla T4. This adds 2,064 paired item outcomes to the development sample.

| Checkpoint | Quant | Exact macro accuracy | Change vs reference (pp) | Correct / 516 | CUDA 8k / 32k (GiB) | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|
| E2B | BF16 | 85.49% | 0.00 | 433 | 4.39 / 4.56 | 42.5 |
| E2B | Q8_0 | 85.56% | +0.07 | 433 | 2.50 / 2.66 | 69.5 |
| E2B | Q5_K_M | 85.76% | +0.28 | 436 | 1.74 / 1.91 | 91.6 |
| E2B | Q4_K_M | 84.24% | -1.25 | 425 | 1.51 / 1.68 | 97.4 |
| E4B | BF16 | 90.49% | 0.00 | 459 | 8.98 / 9.38 | 24.1 |
| E4B | Q8_0 | 89.93% | -0.56 | 457 | 5.12 / 5.52 | 36.6 |
| E4B | Q5_K_M | 89.58% | -0.90 | 455 | 3.58 / 3.98 | 51.2 |
| E4B | Q4_K_M | 89.58% | -0.90 | 456 | 3.11 / 3.51 | 47.7 |

Macro accuracy equally weights all six suites, computed from integer item counts. The E4B Q4_K_M score is 4.10 points above the E2B reference; it uses less reported CUDA memory and runs slightly faster on this GPU. Q5_K_M has the same macro score as Q4_K_M with a slightly higher measured decode rate but needs more memory. The two quants pass different items.

## Does size explain quantization sensitivity?

Unlike the Qwen size comparison, both Gemma models retain most of their reference accuracy at Q4_K_M. The difference in macro-score changes (E4B change minus E2B change) is +0.35 pp, rather than the clear separation observed on Qwen 2B and 4B. Descriptive 95% paired bootstrap intervals resample the same item IDs within each suite across both checkpoints, 2,000 draws using seed 1234:

| Quant | Difference in changes (pp) | 95% interval (pp) |
|---|---:|---:|
| Q8_0 | -0.63 | [-2.71, 1.32] |
| Q5_K_M | -1.18 | [-4.10, 1.74] |
| Q4_K_M | +0.35 | [-2.36, 2.92] |

All intervals include zero. On these two Gemma checkpoints there is no clear size-dependent difference at the shared formats. These are separate trained checkpoints, not a controlled scaling experiment, and nominal quant formats do not guarantee identical tensor allocation or calibration.

## Memory and divergence caveats

Gemma 4 E4B has 4.5B effective and 8B total parameters; E2B has 2.3B effective and 5.1B total. Per-layer embedding lookups can use host memory. Full layer offload (43/43 for E4B and 36/36 for E2B) is not equivalent to all model weights being GPU-resident. Host memory is not measured; these figures describe CUDA allocations only. For example, the E4B Q4 artifact is 4.98 GB on disk but reports 3.11 GiB CUDA buffers at 8k context.

The E4B reference's direct perplexity is 50.0417, while Q8 perplexity is 50.126142. The direct ratio is about 1.0017, not the encoded-reference ratio of 1.082694 reported by llama-perplexity. The same distinction is [documented for E2B](gemma-4-e2b-it.md); the frozen reported measurements remain unchanged. The E4B Q4 mean KL is 0.102187 versus E2B's 0.163568, but this difference alone does not tell how much individual task accuracy is lost.

## Development prediction update

Adding Gemma E4B gives six checkpoints, four families and 18 shared non-reference configurations. On leave-one-family-out validation, aggregate lost-pass MAE in pp is 3.436 for format alone, 5.669 with normalized KL and 7.384 with normalized top-1 disagreement. Net macro delta MAE is 1.189, 1.502 and 2.254 respectively. The divergence features still do not improve on format alone.

The [item-level predictor](item-loss-prediction.md) improves equal-config Brier score from 0.057275 to 0.055969 (2.3% lower). This remains development evidence, with no new independent family in this run. Do not tune it on the designated future independent-family test.

Raw data: [E2B](../results/gemma-4-e2b-it/) · [E4B](../results/gemma-4-e4b-it/README.md).
