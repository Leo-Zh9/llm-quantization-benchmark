# Choosing a small quantized language model

V1 includes 24 model/precision combinations across four pinned checkpoints, totaling 12,384 item outcomes. All used the same 516 frozen items across six tasks, matching input and scorer hashes, llama.cpp b13350 (557d16642), one fully offloaded Tesla T4 per quant, greedy decoding with thinking disabled where supported, and serial long-context requests. Model-specific templates differ. The older concurrent Qwen ladder (6,192 outcomes) is retained separately. It is not part of this comparison.

## Common formats

Macro accuracy equally weights the six suites; correct counts weight items. Deltas are percentage points against each model's BF16 GGUF converted to F16 for T4. Values here use exact item counts; generated reports use rounded task scores and may differ by 0.01 point. CUDA buffer totals are not system RAM or total process VRAM. Speed is tg128, not end-to-end latency.

| Model | Quant | Correct | Macro % | Delta pp | CUDA GiB 8k | CUDA GiB 32k | tok/s | Lost/gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma E2B | BF16 | 433/516 | 85.49 | +0.00 | 4.39 | 4.56 | 42.5 | 0/0 |
| Gemma E2B | Q8_0 | 433/516 | 85.56 | +0.07 | 2.50 | 2.66 | 69.5 | 12/12 |
| Gemma E2B | Q5_K_M | 436/516 | 85.76 | +0.28 | 1.74 | 1.91 | 91.6 | 20/23 |
| Gemma E2B | Q4_K_M | 425/516 | 84.24 | -1.25 | 1.51 | 1.68 | 97.4 | 29/21 |
| Ministral 3B | BF16 | 392/516 | 78.26 | +0.00 | 7.27 | 9.73 | 32.8 | 0/0 |
| Ministral 3B | Q8_0 | 390/516 | 77.78 | -0.49 | 4.30 | 6.76 | 50.2 | 19/17 |
| Ministral 3B | Q5_K_M | 394/516 | 78.75 | +0.49 | 3.20 | 5.66 | 67.4 | 23/25 |
| Ministral 3B | Q4_K_M | 387/516 | 77.43 | -0.83 | 2.89 | 5.36 | 64.7 | 37/32 |
| Llama 3B | BF16 | 376/516 | 76.55 | +0.00 | 6.94 | 9.59 | 35.5 | 0/0 |
| Llama 3B | Q8_0 | 370/516 | 75.44 | -1.11 | 4.13 | 6.78 | 48.3 | 18/12 |
| Llama 3B | Q5_K_M | 364/516 | 74.61 | -1.94 | 3.11 | 5.76 | 78.1 | 33/21 |
| Llama 3B | Q4_K_M | 348/516 | 72.04 | -4.51 | 2.83 | 5.47 | 59.0 | 56/28 |
| Qwen 4B | BF16 | 475/516 | 92.71 | +0.00 | 8.21 | 8.99 | 28.3 | 0/0 |
| Qwen 4B | Q8_0 | 475/516 | 92.71 | +0.00 | 4.54 | 5.32 | 45.4 | 10/10 |
| Qwen 4B | Q5_K_M | 473/516 | 92.43 | -0.28 | 3.30 | 4.07 | 53.9 | 14/12 |
| Qwen 4B | Q4_K_M | 472/516 | 92.22 | -0.49 | 2.92 | 3.70 | 60.0 | 16/13 |

## Lower precision in Qwen 4B

These formats were evaluated only for this checkpoint in V1; similar quant names across different recipes are not guaranteed to be equivalent.

| Model | Quant | Correct | Macro % | Delta pp | CUDA GiB 8k | CUDA GiB 32k | tok/s | Lost/gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 4B | Q6_K | 476/516 | 92.85 | +0.14 | 3.65 | 4.43 | 53.0 | 11/12 |
| Qwen 4B | UD-Q4_K_XL | 468/516 | 91.39 | -1.32 | 3.08 | 3.85 | 60.1 | 19/12 |
| Qwen 4B | IQ4_XS | 463/516 | 90.42 | -2.29 | 2.68 | 3.45 | 68.7 | 23/11 |
| Qwen 4B | Q3_K_M | 463/516 | 90.35 | -2.36 | 2.50 | 3.28 | 54.9 | 29/17 |
| Qwen 4B | UD-IQ3_XXS | 441/516 | 86.25 | -6.46 | 2.18 | 2.96 | 54.0 | 50/16 |
| Qwen 4B | UD-Q2_K_XL | 415/516 | 81.67 | -11.04 | 2.18 | 2.95 | 55.1 | 71/11 |
| Qwen 4B | UD-IQ2_M | 399/516 | 78.54 | -14.17 | 2.01 | 2.78 | 52.8 | 90/14 |
| Qwen 4B | UD-IQ2_XXS | 166/516 | 38.75 | -53.96 | 1.78 | 2.56 | 57.8 | 316/7 |

Qwen Q4_K_M retains most of the reference score: 472/516 vs 475/516, 60.0 vs 28.3 tok/s (2.12×), and 2.92 vs 8.21 GiB of CUDA buffers at 8k. The smallest UD-IQ2_XXS loses 316 previously correct answers and recovers only seven. Its 38.75% macro accuracy masks perfect performance on the narrow needle retrieval suite. Q3_K_M is slower than IQ4_XS on this card; bits alone do not predict throughput.

## Capability sensitivity

Q4_K_M absolute percentage-point shifts against each reference:

| Model | Coding | Math | Reasoning | Long ctx | Tools | Instructions |
|---|---:|---:|---:|---:|---:|---:|
| Gemma E2B | -3.75 | -4.17 | -0.83 | +0.00 | -2.50 | +3.75 |
| Ministral 3B | -1.25 | +0.83 | -3.33 | +0.00 | +3.75 | -5.00 |
| Llama 3B | -5.00 | -5.83 | -10.00 | +0.00 | -1.25 | -5.00 |
| Qwen 4B | +1.25 | -0.83 | -0.83 | +0.00 | +1.25 | -3.75 |

Q4 is not uniformly destructive: Qwen loses just 0.49 macro points, Llama loses 4.51, and the largest Llama drop is reasoning (10 points). Near-flat aggregate accuracy still hides item flips. Every shared Q4 obtains 36/36 needle retrievals: this measures retrieval only, not general long-document comprehension.

## Workload and memory choices

Screen configurations with reported CUDA allocation plus 512 MiB headroom at the requested context. This does not guarantee total memory fit or speed on another card, especially Gemma's host-side per-layer embeddings. These are maxima on the observed sample, not claims of statistical superiority. Small differences are effectively ties.

| Budget | Context | Configs | Highest macro | Highest coding | Highest tools | Fastest generation |
|---|---|---:|---|---|---|---|
| 6 GiB | 8k | 21 | Qwen 4B Q6_K (92.8%) | Qwen 4B Q4_K_M (92.5%) | Qwen 4B Q3_K_M (98.8%) | Gemma E2B Q4_K_M (97.4 tok/s) |
| 6 GiB | 32k | 17 | Qwen 4B Q6_K (92.8%) | Qwen 4B Q4_K_M (92.5%) | Qwen 4B Q3_K_M (98.8%) | Gemma E2B Q4_K_M (97.4 tok/s) |
| 8 GiB | 8k | 23 | Qwen 4B Q6_K (92.8%) | Qwen 4B Q4_K_M (92.5%) | Qwen 4B Q3_K_M (98.8%) | Gemma E2B Q4_K_M (97.4 tok/s) |
| 8 GiB | 32k | 21 | Qwen 4B Q6_K (92.8%) | Qwen 4B Q4_K_M (92.5%) | Qwen 4B Q3_K_M (98.8%) | Gemma E2B Q4_K_M (97.4 tok/s) |
| 12 GiB | 8k | 24 | Qwen 4B Q6_K (92.8%) | Qwen 4B Q4_K_M (92.5%) | Qwen 4B Q3_K_M (98.8%) | Gemma E2B Q4_K_M (97.4 tok/s) |
| 12 GiB | 32k | 24 | Qwen 4B Q6_K (92.8%) | Qwen 4B Q4_K_M (92.5%) | Qwen 4B Q3_K_M (98.8%) | Gemma E2B Q4_K_M (97.4 tok/s) |

Practical starting point: Qwen 4B Q4_K_M when task accuracy matters and the measured buffer budget fits; Gemma E2B Q5_K_M when throughput and smaller CUDA allocations matter. Gemma Q4_K_M is fastest here, but Q5 retains a higher measured macro score. For tool calling and coding, inspect that task's absolute score instead of relying on the overall retention column.

## Paired uncertainty

10,000 stratified paired bootstrap draws (seed 20261227, sampled with replacement within each suite; equal suite weights). Intervals describe item-level sampling under this benchmark only. Shared task structure can make them overoptimistic; they do not estimate GPU-run or model-family variability.

| Model | Quant | Macro delta pp | 95% descriptive interval pp |
|---|---|---:|---:|
| Gemma E2B | Q8_0 | +0.07 | [-1.60, +1.74] |
| Gemma E2B | Q5_K_M | +0.28 | [-1.88, +2.50] |
| Gemma E2B | Q4_K_M | -1.25 | [-3.68, +1.11] |
| Ministral 3B | Q8_0 | -0.49 | [-2.64, +1.60] |
| Ministral 3B | Q5_K_M | +0.49 | [-1.88, +2.85] |
| Ministral 3B | Q4_K_M | -0.83 | [-3.61, +1.88] |
| Llama 3B | Q8_0 | -1.11 | [-2.85, +0.62] |
| Llama 3B | Q5_K_M | -1.94 | [-4.24, +0.35] |
| Llama 3B | Q4_K_M | -4.51 | [-7.43, -1.60] |
| Qwen 4B | Q8_0 | +0.00 | [-1.46, +1.46] |
| Qwen 4B | Q5_K_M | -0.28 | [-2.08, +1.53] |
| Qwen 4B | Q4_K_M | -0.49 | [-2.36, +1.39] |

The near-zero differences should not be described as quantization making models smarter.

## Historical vs serial Qwen

Identical item IDs were paired across both ladders. The historic run lacks model/input/scorer hashes and used concurrent long-context requests, so the differences cannot be attributed to concurrency alone.

| Quant | Historical correct | Serial correct | Pass/fail changed |
|---|---:|---:|---:|
| BF16 | 476 | 475 | 1 |
| Q8_0 | 476 | 475 | 11 |
| Q6_K | 475 | 476 | 7 |
| Q5_K_M | 471 | 473 | 14 |
| UD-Q4_K_XL | 464 | 468 | 12 |
| Q4_K_M | 475 | 472 | 7 |
| IQ4_XS | 465 | 463 | 8 |
| Q3_K_M | 465 | 463 | 10 |
| UD-IQ3_XXS | 437 | 441 | 26 |
| UD-Q2_K_XL | 420 | 415 | 33 |
| UD-IQ2_M | 402 | 399 | 33 |
| UD-IQ2_XXS | 154 | 166 | 22 |

184 of 6,192 paired pass/fail outcomes changed. Use the pinned serial run for cross-model comparisons, not a mix of results from the two cohorts.

## Limits and reproduction

- Only these model checkpoints and uploader recipes were tested. No general architecture ranking or causal size effect can be inferred.
- The benchmark uses a small subset of HumanEval, GSM8K, BIG-Bench Hard, BFCL and IFEval; retrieval is a separate synthetic needle test. Coding tests check a function against supplied tests, not production engineering. Tool scoring evaluates the selected function and normalized arguments, not the actual tool execution.
- KLD and top-1 agreement are model-specific, bounded by the encoded reference implementation. They are not comparable universal quality thresholds.
- Phi-4 Mini and Gemma 3 were excluded for tool-interface incompatibility, not scored as zero.
- The data and exact model revisions are in the repository. To reproduce, use the Kaggle runner and verify the resulting archive with `python -m qrc audit <slug> --full-offload`.

Full reports: [Gemma E2B](gemma-4-e2b-it.md), [Ministral 3B](ministral-3-3b-instruct-2512.md), [Llama 3B](llama-3.2-3b-instruct.md), [Qwen 4B](qwen3.5-4b-serial.md). Historical data: [Qwen concurrent](qwen3.5-4b.md).
