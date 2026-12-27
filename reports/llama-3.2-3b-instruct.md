# Llama 3.2 3B Instruct

Released 2024-09-25 · 3B dense · Llama 3.2 Community · GGUFs from [unsloth/Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/tree/e7d0997e49c9cb00d88b4c1a6a16aa894b0bbc31)

**Verdict:** On 6 GB at 8k context use Q8_0; on 8 GB at 8k context use BF16; on 12 GB at 8k context use BF16; quality drops at Q4_K_M (reasoning hit hardest).

**Long-context protocol:** serial; input/scorer hashes recorded.

Community GGUF conversion; run the smoke checks before the full ladder.

| Quant | GB | VRAM 8k | VRAM 32k | tok/s Tesla T4 | prefill Tesla T4 | KLD | Top-1 same | Coding | Math | Reasoning | Long ctx | Tools | Instr. | Overall retained | Worst | Flips | Lost / gained | Macro accuracy | Delta pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BF16** | 6.43 | 6.9 GB | 9.6 GB | 36 | 2870 | 0 | 100% | 69 | 78 | 51 | 97 | 91 | 74 | ref | — | — | — | 76.55% | +0.00 |
| Q8_0 | 3.42 | 4.1 GB | 6.8 GB | 48 | 2567 | 0.001 | 98.0% | 95% | 99% | 98% | 100% | 100% | 98% | 98.4% | Coding 95% | 5.8% | 18 / 12 | 75.44% | -1.11 |
| Q5_K_M | 2.32 | 3.1 GB | 5.8 GB | 78 | 2696 | 0.008 | 95.3% | 95% | 101% | 85% | 100% | 103% | 95% | 96.4% | Reasoning 85% | 10.5% | 33 / 21 | 74.61% | -1.94 |
| Q4_K_M | 2.02 | 2.8 GB | 5.5 GB | 59 | 2466 | 0.021 | 92.7% | 93% | 92% | 80% | 100% | 99% | 93% | 92.9% | Reasoning 80% | 16.3% | 56 / 28 | 72.04% | -4.51 |

### Changed answers by suite (lost / gained)

| Quant | Coding | Math | Reasoning | Long ctx | Tools | Instr. |
|---|---|---|---|---|---|---|
| Q8_0 | 3 / 0 | 3 / 2 | 8 / 7 | 0 / 0 | 0 / 0 | 4 / 3 |
| Q5_K_M | 3 / 0 | 5 / 6 | 19 / 10 | 0 / 0 | 0 / 2 | 6 / 3 |
| Q4_K_M | 7 / 3 | 15 / 8 | 23 / 11 | 0 / 0 | 1 / 0 | 10 / 6 |

The BF16 row shows raw scores (% correct). Every other row is the % of the BF16 score it keeps. Overall equally weights all six suites and is undefined if any reference score is zero; Worst is the measurable suite that lost the most. Macro accuracy is the equal-weight mean of absolute suite accuracies; Delta pp is its percentage-point difference from BF16. Flips is the share of items whose pass/fail differs from BF16, which shows changes that averages hide. Lost / gained counts reference passes that became misses and reference misses that became passes; the table above breaks those counts down by suite. Both directions can change while net accuracy stays flat. With 36–120 items per suite, small differences are descriptive, not a test of statistical significance.

Quality measured on Tesla T4 with llama.cpp b13350 (557d16642); KLD over 40×512 tokens of wikitext-2 against BF16. VRAM is llama.cpp's reported CUDA buffer total (weights + KV + compute) on the quality-run GPU, not system RAM. Full layer offload does not guarantee every tensor is GPU-resident. \* = didn't fit on that card, so some layers ran on the CPU.
