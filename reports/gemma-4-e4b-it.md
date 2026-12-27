# Gemma 4 E4B IT

Released 2026-04-02 · 4.5B effective / 8B total · Apache-2.0 · GGUFs from [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/bfc15c382204943c3a8fff0c750b94ae2364d7a3)

**Verdict:** On 6 GB at 8k context use Q4_K_M; on 8 GB at 8k context use Q4_K_M; on 12 GB at 8k context use Q4_K_M.

**Long-context protocol:** serial; input/scorer hashes recorded.

Matched size comparison with Gemma 4 E2B IT. Text-only community GGUF conversion; excludes vision and audio projectors, MTP and QAT. Per-layer embedding lookups use host memory; T4 full-offload fit and native tools require preflight.

[Run provenance and matched-size comparison](../results/gemma-4-e4b-it/README.md).

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall retained | Worst | Flips | Lost / gained | Macro accuracy | Delta pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 14.97 | 9.0 GB | 9.4 GB | 24 | 1144 | 0 | 100% | 96 | 91 | 81 | 100 | 95 | 80 | ref | — | — | — | 90.48% | +0.00 |
| Q8_0 | 8.19 | 5.1 GB | 5.5 GB | 37 | 2779 | 0.003 | 97.6% | 97% | 101% | 101% | 100% | 100% | 97% | 99.4% | Instr. 97% | 2.7% | 8 / 6 | 89.93% | -0.55 |
| Q5_K_M | 5.48 | 3.6 GB | 4.0 GB | 51 | 2925 | 0.036 | 92.4% | 95% | 99% | 102% | 100% | 99% | 100% | 99.1% | Coding 95% | 5.0% | 15 / 11 | 89.58% | -0.90 |
| Q4_K_M | 4.98 | 3.1 GB | 3.5 GB | 48 | 2688 | 0.102 | 87.0% | 97% | 100% | 104% | 100% | 97% | 95% | 99.0% | Instr. 95% | 4.8% | 14 / 11 | 89.58% | -0.90 |

### Changed answers by suite (lost / gained)

| Quant | Coding | Math | Reasoning | Long ctx | Tools | Instr. |
|---|---|---|---|---|---|---|
| Q8_0 | 2 / 0 | 1 / 2 | 2 / 3 | 0 / 0 | 0 / 0 | 3 / 1 |
| Q5_K_M | 4 / 0 | 2 / 1 | 5 / 7 | 0 / 0 | 1 / 0 | 3 / 3 |
| Q4_K_M | 2 / 0 | 2 / 2 | 5 / 9 | 0 / 0 | 2 / 0 | 3 / 0 |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from BF16. Flips is the share of items whose pass/fail differs from BF16, which shows changes that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With 36–120 items per suite, small differences are descriptive, not a test of statistical significance.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. \* = didn't fit on that card, so some layers ran on the CPU.
