# Ministral 3 3B Instruct

Released 2025-12-02 · 3.4B dense · Apache-2.0 · GGUFs from [mistralai/Ministral-3-3B-Instruct-2512-GGUF](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/tree/eb599d408350ea2bb60452cb86be7c7b2fc28227)

**Verdict:** On 6 GB at 8k context use Q5_K_M; on 8 GB at 8k context use Q5_K_M; on 12 GB at 8k context use Q5_K_M.

**Long-context protocol:** serial; input/scorer hashes recorded.

Text-only: excludes the 0.4B vision encoder. The official GGUF release has three quantized variants.

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall retained | Worst | Flips | Lost / gained | Macro accuracy | Delta pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 6.87 | 7.3 GB | 9.7 GB | 33 | 2966 | 0 | 100% | 80 | 88 | 63 | 100 | 88 | 51 | ref | — | — | — | 78.26% | +0.00 |
| Q8_0 | 3.65 | 4.3 GB | 6.8 GB | 50 | 2405 | 0.001 | 97.7% | 98% | 101% | 100% | 100% | 100% | 95% | 99.1% | Instr. 95% | 7.0% | 19 / 17 | 77.78% | -0.49 |
| Q5_K_M | 2.47 | 3.2 GB | 5.7 GB | 67 | 2443 | 0.009 | 95.1% | 102% | 98% | 101% | 100% | 103% | 100% | 100.6% | Math 98% | 9.3% | 23 / 25 | 78.75% | +0.49 |
| Q4_K_M | 2.15 | 2.9 GB | 5.4 GB | 65 | 2308 | 0.026 | 92.0% | 98% | 101% | 95% | 100% | 104% | 90% | 98.1% | Instr. 90% | 13.4% | 37 / 32 | 77.43% | -0.83 |

### Changed answers by suite (lost / gained)

| Quant | Coding | Math | Reasoning | Long ctx | Tools | Instr. |
|---|---|---|---|---|---|---|
| Q8_0 | 2 / 1 | 2 / 3 | 7 / 7 | 0 / 0 | 0 / 0 | 8 / 6 |
| Q5_K_M | 3 / 4 | 5 / 3 | 9 / 10 | 0 / 0 | 0 / 2 | 6 / 6 |
| Q4_K_M | 4 / 3 | 5 / 6 | 17 / 13 | 0 / 0 | 0 / 3 | 11 / 7 |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from BF16. Flips is the share of items whose pass/fail differs from BF16, which shows changes that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With 36–120 items per suite, small differences are descriptive, not a test of statistical significance.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. \* = didn't fit on that card, so some layers ran on the CPU.
