# Qwen3.5-2B

Released 2026-03-02 · 2B dense · Apache-2.0 · GGUFs from [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae)

**Verdict:** On 6 GB at 8k context use Q8_0; on 8 GB at 8k context use Q8_0; on 12 GB at 8k context use Q8_0; quality drops at UD-Q4_K_XL (tools hit hardest).

**Long-context protocol:** serial; input/scorer hashes recorded.

Same-family size comparison with the pinned Qwen3.5-4B serial ladder; same uploader and twelve named quantization formats. Text-only, non-thinking; artifact recipes may still differ by checkpoint.

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall retained | Worst | Flips | Lost / gained | Macro accuracy | Delta pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 3.78 | 3.7 GB | 4.0 GB | 60 | 4245 | 0 | 100% | 59 | 79 | 70 | 100 | 82 | 68 | ref | — | — | — | 76.32% | +0.00 |
| Q8_0 | 2.01 | 2.0 GB | 2.3 GB | 84 | 3770 | 0.001 | 97.8% | 100% | 101% | 99% | 100% | 100% | 94% | 99.1% | Instr. 94% | 7.2% | 20 / 17 | 75.70% | -0.62 |
| Q6_K | 1.57 | 1.6 GB | 1.9 GB | 111 | 3833 | 0.004 | 96.4% | 100% | 92% | 100% | 100% | 94% | 102% | 97.9% | Math 92% | 11.8% | 36 / 25 | 74.58% | -1.74 |
| Q5_K_M | 1.44 | 1.5 GB | 1.8 GB | 90 | 3379 | 0.007 | 95.1% | 98% | 97% | 94% | 100% | 105% | 98% | 98.6% | Reasoning 94% | 13.4% | 38 / 31 | 75.42% | -0.90 |
| UD-Q4_K_XL | 1.34 | 1.4 GB | 1.7 GB | 122 | 3776 | 0.016 | 93.1% | 96% | 89% | 100% | 100% | 88% | 93% | 94.3% | Tools 88% | 17.4% | 57 / 33 | 72.01% | -4.31 |
| Q4_K_M | 1.28 | 1.4 GB | 1.7 GB | 99 | 3458 | 0.022 | 92.4% | 85% | 88% | 87% | 100% | 89% | 94% | 90.7% | Coding 85% | 20.0% | 71 / 32 | 69.72% | -6.60 |
| IQ4_XS | 1.17 | 1.3 GB | 1.6 GB | 134 | 4069 | 0.033 | 90.4% | 83% | 94% | 101% | 100% | 100% | 102% | 96.6% | Coding 83% | 15.5% | 46 / 34 | 74.17% | -2.15 |
| Q3_K_M | 1.11 | 1.2 GB | 1.5 GB | 99 | 3369 | 0.078 | 86.1% | 89% | 83% | 94% | 100% | 73% | 89% | 88.0% | Tools 73% | 25.6% | 91 / 41 | 67.36% | -8.96 |
| UD-IQ3_XXS | 0.93 | 1.0 GB | 1.3 GB | 118 | 3308 | 0.153 | 79.8% | 62% | 75% | 69% | 100% | 62% | 78% | 74.2% | Coding 62% | 30.0% | 130 / 25 | 57.92% | -18.40 |
| UD-Q2_K_XL | 0.97 | 1.1 GB | 1.4 GB | 103 | 2682 | 0.237 | 76.3% | 51% | 71% | 65% | 100% | 30% | 72% | 64.9% | Tools 30% | 39.0% | 171 / 30 | 50.90% | -25.42 |
| UD-IQ2_M | 0.86 | 1.0 GB | 1.3 GB | 112 | 3477 | 0.268 | 75.6% | 38% | 60% | 43% | 89% | 5% | 52% | 47.7% | Tools 5% | 46.5% | 224 / 16 | 37.94% | -38.38 |
| UD-IQ2_XXS | 0.77 | 0.9 GB | 1.2 GB | 111 | 3370 | 0.688 | 61.1% | 11% | 12% | 7% | 58% | 0% | 20% | 18.0% | Tools 0% | 65.5% | 333 / 5 | 15.42% | -60.90 |

### Changed answers by suite (lost / gained)

| Quant | Coding | Math | Reasoning | Long ctx | Tools | Instr. |
|---|---|---|---|---|---|---|
| Q8_0 | 1 / 1 | 5 / 6 | 9 / 8 | 0 / 0 | 0 / 0 | 5 / 2 |
| Q6_K | 3 / 3 | 11 / 3 | 13 / 13 | 0 / 0 | 5 / 1 | 4 / 5 |
| Q5_K_M | 2 / 1 | 8 / 5 | 20 / 15 | 0 / 0 | 0 / 3 | 8 / 7 |
| UD-Q4_K_XL | 6 / 4 | 17 / 7 | 17 / 17 | 0 / 0 | 8 / 0 | 9 / 5 |
| Q4_K_M | 10 / 3 | 17 / 6 | 26 / 15 | 0 / 0 | 8 / 1 | 10 / 7 |
| IQ4_XS | 9 / 1 | 11 / 5 | 15 / 16 | 0 / 0 | 3 / 3 | 8 / 9 |
| Q3_K_M | 13 / 8 | 22 / 6 | 21 / 16 | 0 / 0 | 19 / 1 | 16 / 10 |
| UD-IQ3_XXS | 21 / 3 | 26 / 2 | 37 / 11 | 0 / 0 | 28 / 3 | 18 / 6 |
| UD-Q2_K_XL | 25 / 2 | 32 / 4 | 41 / 12 | 0 / 0 | 49 / 3 | 24 / 9 |
| UD-IQ2_M | 30 / 1 | 41 / 3 | 57 / 9 | 4 / 0 | 63 / 0 | 29 / 3 |
| UD-IQ2_XXS | 42 / 0 | 85 / 1 | 80 / 2 | 15 / 0 | 66 / 0 | 45 / 2 |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from BF16. Flips is the share of items whose pass/fail differs from BF16, which shows changes that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With 36–120 items per suite, small differences are descriptive, not a test of statistical significance.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. \* = didn't fit on that card, so some layers ran on the CPU.
