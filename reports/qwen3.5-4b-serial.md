# Qwen3.5-4B (serial)

Released 2026-03-02 · 4B dense · Apache-2.0 · GGUFs from [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)

**Verdict:** On 6 GB at 8k context use Q4_K_M; on 8 GB at 8k context use Q4_K_M; on 12 GB at 8k context use Q4_K_M; quality drops at UD-IQ3_XXS (coding hit hardest).

**Long-context protocol:** serial; input/scorer hashes recorded.

Pinned serial rerun of the historical ladder. All twelve uploader file sizes match the earlier recorded sizes to two decimal places; the original artifacts were not hashed, so exact byte identity is unverified.

[Run provenance and limitations](../results/qwen3.5-4b-serial/README.md)

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall retained | Worst | Flips | Lost / gained | Macro accuracy | Delta pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 8.42 | 8.2 GB | 9.0 GB | 28 | 2071 | 0 | 100% | 91 | 91 | 94 | 100 | 96 | 84 | ref | — | — | — | 92.71% | +0.00 |
| Q8_0 | 4.48 | 4.5 GB | 5.3 GB | 45 | 1790 | 0.003 | 97.5% | 97% | 102% | 98% | 100% | 100% | 103% | 100.1% | Coding 97% | 3.9% | 10 / 10 | 92.71% | +0.00 |
| Q6_K | 3.53 | 3.7 GB | 4.4 GB | 53 | 1768 | 0.006 | 96.6% | 100% | 101% | 100% | 100% | 100% | 100% | 100.2% | Coding 100% | 4.5% | 11 / 12 | 92.85% | +0.14 |
| Q5_K_M | 3.14 | 3.3 GB | 4.1 GB | 54 | 1694 | 0.008 | 95.4% | 97% | 100% | 98% | 100% | 101% | 101% | 99.7% | Coding 97% | 5.0% | 14 / 12 | 92.43% | -0.28 |
| UD-Q4_K_XL | 2.91 | 3.1 GB | 3.9 GB | 60 | 1714 | 0.017 | 93.4% | 93% | 98% | 100% | 100% | 101% | 99% | 98.5% | Coding 93% | 6.0% | 19 / 12 | 91.39% | -1.32 |
| Q4_K_M | 2.74 | 2.9 GB | 3.7 GB | 60 | 1702 | 0.022 | 92.8% | 101% | 99% | 99% | 100% | 101% | 96% | 99.4% | Instr. 96% | 5.6% | 16 / 13 | 92.22% | -0.49 |
| IQ4_XS | 2.48 | 2.7 GB | 3.4 GB | 69 | 1895 | 0.032 | 91.7% | 97% | 100% | 97% | 100% | 100% | 90% | 97.4% | Instr. 90% | 6.6% | 23 / 11 | 90.42% | -2.29 |
| Q3_K_M | 2.29 | 2.5 GB | 3.3 GB | 55 | 1581 | 0.075 | 87.0% | 89% | 98% | 100% | 100% | 103% | 94% | 97.3% | Coding 89% | 8.9% | 29 / 17 | 90.35% | -2.36 |
| UD-IQ3_XXS | 1.95 | 2.2 GB | 3.0 GB | 54 | 1702 | 0.149 | 82.3% | 86% | 96% | 96% | 100% | 87% | 93% | 93.0% | Coding 86% | 12.8% | 50 / 16 | 86.25% | -6.46 |
| UD-Q2_K_XL | 1.94 | 2.2 GB | 2.9 GB | 55 | 1344 | 0.224 | 79.4% | 78% | 91% | 90% | 100% | 90% | 78% | 87.7% | Instr. 78% | 15.9% | 71 / 11 | 81.67% | -11.04 |
| UD-IQ2_M | 1.76 | 2.0 GB | 2.8 GB | 53 | 1499 | 0.250 | 77.9% | 68% | 90% | 88% | 100% | 83% | 76% | 84.4% | Coding 68% | 20.2% | 90 / 14 | 78.54% | -14.17 |
| UD-IQ2_XXS | 1.52 | 1.8 GB | 2.6 GB | 58 | 1627 | 0.538 | 68.2% | 23% | 39% | 26% | 100% | 23% | 34% | 41.0% | Coding 23% | 62.6% | 316 / 7 | 38.75% | -53.96 |

### Changed answers by suite (lost / gained)

| Quant | Coding | Math | Reasoning | Long ctx | Tools | Instr. |
|---|---|---|---|---|---|---|
| Q8_0 | 3 / 1 | 3 / 5 | 3 / 1 | 0 / 0 | 0 / 0 | 1 / 3 |
| Q6_K | 3 / 3 | 3 / 4 | 2 / 2 | 0 / 0 | 0 / 0 | 3 / 3 |
| Q5_K_M | 5 / 3 | 3 / 3 | 4 / 2 | 0 / 0 | 0 / 1 | 2 / 3 |
| UD-Q4_K_XL | 8 / 3 | 5 / 3 | 3 / 3 | 0 / 0 | 0 / 1 | 3 / 2 |
| Q4_K_M | 2 / 3 | 3 / 2 | 5 / 4 | 0 / 0 | 0 / 1 | 6 / 3 |
| IQ4_XS | 6 / 4 | 2 / 2 | 6 / 3 | 0 / 0 | 1 / 1 | 8 / 1 |
| Q3_K_M | 10 / 2 | 8 / 6 | 5 / 5 | 0 / 0 | 0 / 2 | 6 / 2 |
| UD-IQ3_XXS | 12 / 2 | 10 / 6 | 8 / 3 | 0 / 0 | 11 / 1 | 9 / 4 |
| UD-Q2_K_XL | 17 / 1 | 13 / 3 | 13 / 2 | 0 / 0 | 9 / 1 | 19 / 4 |
| UD-IQ2_M | 25 / 2 | 15 / 4 | 18 / 5 | 0 / 0 | 14 / 1 | 18 / 2 |
| UD-IQ2_XXS | 56 / 0 | 68 / 2 | 87 / 3 | 0 / 0 | 60 / 1 | 45 / 1 |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from BF16. Flips is the share of items whose pass/fail differs from BF16, which shows changes that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With 36–120 items per suite, small differences are descriptive, not a test of statistical significance.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. \* = didn't fit on that card, so some layers ran on the CPU.
