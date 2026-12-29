# Qwen3 1.7B: five-suite results

Four community GGUF conditions from [unsloth/Qwen3-1.7B-GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/tree/d7f544eead698dbd1f15126ef60b45a1e1933222) were evaluated on the separate, preregistered [five-suite protocol](noncoding-cohort-protocol.md). The BF16 publisher artifact was converted to F16 for T4; BF16 remains the reference label. The [score-only archive](../noncoding-scores/README.md) contains 1,744 outcomes (436 per condition) from a completed Kaggle saved version 2. Coding was not executed or scored. None of these results enter the historical six-suite comparison or predictors.

## Accuracy

Counts are correct outcomes. Macro accuracy weights all five suites equally. Retention divides macro accuracy by reference macro accuracy. Lost and gained count paired flips relative to the same reference items.

| Quant | Math /120 | Reasoning /120 | Long ctx /36 | Tools /80 | Instruction /80 | Total /436 | Macro | Retention | Lost / gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 93 | 65 | 36 | 75 | 55 | 324 | 78.83% | 100% | 0 / 0 |
| Q8_0 | 96 | 68 | 35 | 76 | 53 | 328 | 79.03% | 100.25% | 17 / 21 |
| Q5_K_M | 91 | 71 | 36 | 73 | 51 | 322 | 78.00% | 98.94% | 32 / 30 |
| Q4_K_M | 91 | 64 | 34 | 74 | 50 | 313 | 75.72% | 96.05% | 45 / 34 |

The Q5 net loss is only two correct items, but 62 outcomes change. Reasoning gains six net passes (14 lost, 20 gained), while instruction following loses four. Q4 loses eleven net passes, with 79 changed outcomes and a 3.11-point macro loss. Its largest net suite loss is instruction following (five fewer passes; −6.25 pp); the two long-context misses also matter because that suite has only 36 items. Native structured-tool counts were 79, 79, 80 and 78 respectively; these are not the tool-correct counts in the table.

### Paired differences

Cells show lost/gained items; delta in percentage points [95% paired bootstrap interval]. Samples are drawn within each suite using the same item indices across conditions (2,000 draws, seed 1234). The macro interval weights suites equally. These conditional intervals describe item resampling, not repeated runs; they are not multiplicity-adjusted.

| Quant | Math | Reasoning | Long ctx | Tools | Instruction | Macro delta [95% interval] |
|---|---|---|---|---|---|---|
| Q8_0 | 3/6; +2.50 [−2.50, +7.50] | 11/14; +2.50 [−5.83, +10.83] | 1/0; −2.78 [−8.33, 0.00] | 0/1; +1.25 [0.00, +3.75] | 2/0; −2.50 [−6.25, 0.00] | +0.19 [−2.25, +2.53] |
| Q5_K_M | 8/6; −1.67 [−7.50, +4.17] | 14/20; +5.00 [−4.17, +15.00] | 0/0; 0.00 [0.00, 0.00] | 2/0; −2.50 [−6.25, 0.00] | 8/4; −5.00 [−13.75, +3.75] | −0.83 [−3.83, +1.92] |
| Q4_K_M | 11/9; −1.67 [−8.33, +5.00] | 21/20; −0.83 [−11.67, +10.00] | 2/0; −5.56 [−13.89, 0.00] | 3/2; −1.25 [−6.25, +3.75] | 8/3; −6.25 [−15.00, +1.25] | −3.11 [−6.78, +0.36] |

All three macro intervals include zero. Q8's slightly higher observed score is not evidence of better general intelligence, and the zero-width Q5 retrieval interval reflects identical outcomes on the observed items, not certainty about other prompts.

## Hardware and distortion

| Quant | File (GiB) | Decode tok/s (SD) | Prefill tok/s (SD) | 8k CUDA buffers (MiB) | 32k CUDA buffers (MiB) | PPL ratio | Mean KL | P99 KL | Top-1 agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 3.211 | 63.4 (0.6) | 5,267.3 (403.3) | 4,238.0 | 6,950.0 | — | — | — | — |
| Q8_0 | 1.708 | 99.4 (0.5) | 4,642.8 (82.8) | 2,699.8 | 5,411.8 | 1.022466 | 0.003667 | 0.030958 | 97.225% |
| Q5_K_M | 1.171 | 114.2 (0.8) | 4,389.7 (47.9) | 2,149.9 | 4,861.9 | 1.013914 | 0.020570 | 0.213539 | 94.020% |
| Q4_K_M | 1.031 | 124.5 (0.7) | 4,549.1 (65.2) | 2,006.4 | 4,718.4 | 1.064452 | 0.060350 | 0.691433 | 90.186% |

Q5 decodes 1.80× as fast as the reference with 49.3% lower 8k CUDA buffer totals (30.0% lower at 32k). Q4 reaches 1.96×, but saves only another 143.5 MiB of measured buffers at either context and incurs more observed score loss. All three quantized variants prefill more slowly than the reference in this test. These are microbenchmark throughput and startup buffer measurements, not end-to-end application latency or total system memory.

The run records the same Tesla T4 physical device, 29/29 GPU layers on all task servers and both VRAM probes, and three throughput repetitions at requested `ngl=99`. Throughput placement was requested, not independently attested layer by layer. KL uses 40 fixed Wikitext chunks and the encoded reference logits, whose baseline PPL differs from the independently printed reference; KL placement is not attested full-offload. Both KL and top-1 agreement are within-ladder measures.

## Provenance and limits

Execution source: `336d8432b351bf72d9f66421239345f94e17347e` (tree `d7d08f83557a0edd6b6161ec7d78a671a8ce27b2`), llama.cpp b13350 (557d16642), Tesla T4 (15,360 MiB reported), driver 580.178.04. Task context 32,768, four slots, fit enabled, temperature 0, top_k 1, seed 0, thinking off; long context runs serially. The model revision, four publisher files, converted reference, binary and logits hashes are in the pinned score archive.

The local archive verifier recomputes scores, paired counts and intervals from its exact numeric rows, and validates the provenance schema and pins. The runner reports private regrading and hardware checks; the derivative alone cannot independently reproduce the raw grading or authenticate the hardware observations. This is one publisher ladder on fixed tasks and one GPU/session, without a reference replay. Different recipes, order effects and unmeasured run-to-run variation limit attribution. It is not an independent-family test; no coding capability, historical cross-cohort comparison, predictor refit or general model-ranking conclusion is supported.
