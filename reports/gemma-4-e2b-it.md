# Gemma 4 E2B IT

Released 2026-04-02 · 2.3B effective / 5.1B total · Apache-2.0 · GGUFs from [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2)

**Verdict:** On 6 GB at 8k context use Q5_K_M; on 8 GB at 8k context use Q5_K_M; on 12 GB at 8k context use Q5_K_M.

**Long-context protocol:** serial; input/scorer hashes recorded.

Text-only community GGUF conversion; excludes vision and audio projectors, MTP and QAT variants. Native tools and full layer offload passed T4 preflight. Per-layer embeddings use host-side lookups; CUDA buffer totals exclude host RAM. [Memory and perplexity notes](../models/gemma-tool-compatibility.md).

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall retained | Worst | Flips | Lost / gained | Macro accuracy | Delta pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 9.28 | 4.4 GB | 4.6 GB | 42 | 3784 | 0 | 100% | 81 | 92 | 74 | 100 | 90 | 75 | ref | — | — | — | 85.49% | +0.00 |
| Q8_0 | 5.05 | 2.5 GB | 2.7 GB | 70 | 5295 | 0.007 | 97.0% | 100% | 95% | 104% | 100% | 100% | 102% | 100.3% | Math 95% | 4.7% | 12 / 12 | 85.56% | +0.07 |
| Q5_K_M | 3.36 | 1.7 GB | 1.9 GB | 92 | 4985 | 0.056 | 91.0% | 98% | 100% | 106% | 100% | 100% | 98% | 100.4% | Instr. 98% | 8.3% | 20 / 23 | 85.76% | +0.28 |
| Q4_K_M | 3.11 | 1.5 GB | 1.7 GB | 97 | 6034 | 0.164 | 85.0% | 95% | 95% | 99% | 100% | 97% | 105% | 98.7% | Coding 95% | 9.7% | 29 / 21 | 84.23% | -1.25 |

### Changed answers by suite (lost / gained)

| Quant | Coding | Math | Reasoning | Long ctx | Tools | Instr. |
|---|---|---|---|---|---|---|
| Q8_0 | 2 / 2 | 5 / 0 | 2 / 6 | 0 / 0 | 0 / 0 | 3 / 4 |
| Q5_K_M | 5 / 4 | 2 / 2 | 7 / 12 | 0 / 0 | 0 / 0 | 6 / 5 |
| Q4_K_M | 6 / 3 | 5 / 0 | 12 / 11 | 0 / 0 | 2 / 0 | 4 / 7 |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from BF16. Flips is the share of items whose pass/fail differs from BF16, which shows changes that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With 36–120 items per suite, small differences are descriptive, not a test of statistical significance.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. \* = didn't fit on that card, so some layers ran on the CPU.
