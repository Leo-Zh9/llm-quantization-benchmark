# Qwen3.5-4B

Released 2026-03-02 · 4B dense · Apache-2.0 · GGUFs from [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)

**Verdict:** On 6 GB at 8k context use Q4_K_M; on 8 GB at 8k context use Q4_K_M; on 12 GB at 8k context use Q4_K_M; quality drops at UD-IQ3_XXS (coding hit hardest).

**Long-context protocol:** legacy / concurrent; input/scorer hashes unrecorded.

[Run provenance and limitations](../results/qwen3.5-4b/README.md)

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall retained | Worst | Flips | Lost / gained | Macro accuracy | Delta pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 8.42 | 8.2 GB | 9.0 GB | 28 | 2052 | 0 | 100% | 91 | 91 | 94 | 100 | 96 | 85 | ref | — | — | — | 92.92% | +0.00 |
| Q8_0 | 4.48 | 4.5 GB | 5.3 GB | 45 | 1757 | 0.003 | 97.5% | 99% | 100% | 100% | 100% | 100% | 101% | 100.0% | Coding 99% | 2.3% | 6 / 6 | 92.92% | +0.00 |
| Q6_K | 3.53 | 3.7 GB | 4.4 GB | 54 | 1782 | 0.006 | 96.6% | 100% | 102% | 98% | 100% | 100% | 99% | 99.8% | Reasoning 98% | 3.7% | 10 / 9 | 92.71% | -0.21 |
| Q5_K_M | 3.14 | 3.3 GB | 4.1 GB | 52 | 1646 | 0.008 | 95.4% | 96% | 102% | 97% | 100% | 101% | 97% | 98.9% | Coding 96% | 5.2% | 16 / 11 | 91.94% | -0.97 |
| UD-Q4_K_XL | 2.91 | 3.1 GB | 3.9 GB | 61 | 1752 | 0.017 | 93.4% | 95% | 98% | 96% | 100% | 101% | 97% | 97.8% | Coding 95% | 6.6% | 23 / 11 | 90.90% | -2.01 |
| Q4_K_M | 2.74 | 2.9 GB | 3.7 GB | 57 | 1667 | 0.022 | 92.8% | 100% | 101% | 99% | 100% | 101% | 97% | 99.7% | Instr. 97% | 5.2% | 14 / 13 | 92.71% | -0.21 |
| IQ4_XS | 2.48 | 2.7 GB | 3.4 GB | 70 | 1922 | 0.032 | 91.7% | 96% | 100% | 98% | 100% | 100% | 91% | 97.5% | Instr. 91% | 6.4% | 22 / 11 | 90.76% | -2.15 |
| Q3_K_M | 2.29 | 2.5 GB | 3.3 GB | 53 | 1536 | 0.075 | 87.0% | 90% | 98% | 99% | 100% | 103% | 96% | 97.6% | Coding 90% | 8.7% | 28 / 17 | 90.83% | -2.08 |
| UD-IQ3_XXS | 1.95 | 2.2 GB | 3.0 GB | 55 | 1735 | 0.149 | 82.3% | 82% | 94% | 96% | 100% | 87% | 91% | 91.9% | Coding 82% | 13.8% | 55 / 16 | 85.48% | -7.43 |
| UD-Q2_K_XL | 1.94 | 2.2 GB | 2.9 GB | 53 | 1312 | 0.224 | 79.4% | 77% | 95% | 90% | 100% | 88% | 79% | 88.4% | Coding 77% | 15.9% | 69 / 13 | 82.36% | -10.56 |
| UD-IQ2_M | 1.76 | 2.0 GB | 2.8 GB | 54 | 1541 | 0.250 | 77.9% | 71% | 91% | 88% | 100% | 83% | 76% | 84.9% | Coding 71% | 19.4% | 87 / 13 | 79.17% | -13.75 |
| UD-IQ2_XXS | 1.52 | 1.8 GB | 2.6 GB | 56 | 1586 | 0.538 | 68.2% | 23% | 37% | 22% | 100% | 17% | 34% | 38.8% | Tools 17% | 64.3% | 327 / 5 | 36.73% | -56.18 |

### Changed answers by suite (lost / gained)

| Quant | Coding | Math | Reasoning | Long ctx | Tools | Instr. |
|---|---|---|---|---|---|---|
| Q8_0 | 2 / 1 | 2 / 2 | 1 / 1 | 0 / 0 | 0 / 0 | 1 / 2 |
| Q6_K | 3 / 3 | 2 / 4 | 2 / 0 | 0 / 0 | 0 / 0 | 3 / 2 |
| Q5_K_M | 5 / 2 | 2 / 4 | 4 / 1 | 0 / 0 | 0 / 1 | 5 / 3 |
| UD-Q4_K_XL | 7 / 3 | 6 / 4 | 6 / 1 | 0 / 0 | 0 / 1 | 4 / 2 |
| Q4_K_M | 3 / 3 | 2 / 3 | 5 / 4 | 0 / 0 | 0 / 1 | 4 / 2 |
| IQ4_XS | 7 / 4 | 2 / 2 | 5 / 3 | 0 / 0 | 1 / 1 | 7 / 1 |
| Q3_K_M | 10 / 3 | 7 / 5 | 5 / 4 | 0 / 0 | 0 / 2 | 6 / 3 |
| UD-IQ3_XXS | 15 / 2 | 12 / 6 | 8 / 4 | 0 / 0 | 11 / 1 | 9 / 3 |
| UD-Q2_K_XL | 18 / 1 | 9 / 4 | 15 / 4 | 0 / 0 | 10 / 1 | 17 / 3 |
| UD-IQ2_M | 23 / 2 | 14 / 4 | 17 / 3 | 0 / 0 | 14 / 1 | 19 / 3 |
| UD-IQ2_XXS | 56 / 0 | 70 / 1 | 90 / 2 | 0 / 0 | 65 / 1 | 46 / 1 |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from BF16. Flips is the share of items whose pass/fail differs from BF16, which shows changes that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With 36–120 items per suite, small differences are descriptive, not a test of statistical significance.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. \* = didn't fit on that card, so some layers ran on the CPU.
