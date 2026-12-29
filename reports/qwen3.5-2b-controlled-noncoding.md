# Controlled Qwen3.5-2B calibration: five-suite results

Does adding an importance matrix improve quality when quantized tensor assignments are held fixed? The [preregistered five-suite protocol](noncoding-cohort-protocol.md#a-controlled-qwen35-2b-calibration-qwen35-2b-controlled-noncoding-v1) tests the observed Q4_K_M (K) and IQ4_XS (IQ) layouts, each with and without calibration. All four quantized artifacts were freshly generated from the same F16 reference, derived from the pinned BF16 source. The layouts differ in bit rate; this is not an equal-budget comparison of quantization algorithms.

Kaggle saved version 2 completed all six task servers, including the identical-reference replay. The [score-only archive](../noncoding-scores/README.md) contains 2,616 outcomes (436 per server; 2,180 primary-condition outcomes and 436 replay outcomes). Coding was excluded before execution. No result is added to the historical six-suite tables or frozen predictors.

## Accuracy

Counts are correct outcomes; the macro weights the five suites equally. Each condition uses the same 436 items. Lost/gained counts are paired against the initial F16 reference; their sum is the number of discordant outcomes. Native JSON counts record structured tool calls and are not tool correctness.

| Condition | Math /120 | Reasoning /120 | Long ctx /36 | Tools /80 | Instruction /80 | Total /436 | Macro | Lost / gained | Native JSON /80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F16 | 95 | 84 | 36 | 66 | 54 | 335 | 79.83% | 0 / 0 | 75 |
| K-none | 84 | 82 | 36 | 53 | 54 | 309 | 74.42% | 64 / 38 | 61 |
| K-cal | 91 | 89 | 35 | 62 | 51 | 328 | 77.69% | 40 / 33 | 70 |
| IQ-none | 92 | 79 | 36 | 54 | 50 | 311 | 74.50% | 59 / 35 | 58 |
| IQ-cal | 86 | 77 | 36 | 63 | 49 | 311 | 75.17% | 57 / 33 | 72 |
| F16 repeat | 95 | 84 | 36 | 66 | 55 | 336 | 80.08% | 0 / 1 | 75 |

Per-suite losses/gains against the initial reference:

| Condition | Math | Reasoning | Long ctx | Tools | Instruction |
|---|---:|---:|---:|---:|---:|
| F16 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| K-none | 20/9 | 22/20 | 0/0 | 14/1 | 8/8 |
| K-cal | 9/5 | 12/17 | 1/0 | 4/0 | 14/11 |
| IQ-none | 15/12 | 23/18 | 0/0 | 14/2 | 7/3 |
| IQ-cal | 17/8 | 21/14 | 0/0 | 6/3 | 13/8 |
| F16 repeat | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 |

## Preregistered contrasts

Cells show suite and macro differences in percentage points [95% paired bootstrap interval]. Each of 2,000 draws (seed 1234) resamples items within suites using the same indices across all six conditions. The interaction is the IQ calibration contrast minus the K calibration contrast, not a binary lost/gained statistic. These intervals are conditional on the observed tasks; they are not multiple-comparison-adjusted or estimates of variability across independent training or GPU sessions.

| Contrast | Math | Reasoning | Long ctx | Tools | Instruction | Macro |
|---|---|---|---|---|---|---|
| K-cal − K-none | +5.83 [−1.67, +13.33] | +5.83 [−3.33, +15.00] | −2.78 [−8.33, 0.00] | +11.25 [+3.75, +20.00] | −3.75 [−13.75, +6.25] | +3.28 [−0.36, +7.17] |
| IQ-cal − IQ-none | −5.00 [−12.50, +2.50] | −1.67 [−11.67, +8.33] | 0.00 [0.00, 0.00] | +11.25 [+2.50, +21.25] | −1.25 [−11.25, +8.75] | +0.67 [−2.92, +4.33] |
| IQ contrast − K contrast | −10.83 [−20.83, −1.67] | −7.50 [−21.67, +5.83] | +2.78 [0.00, +8.33] | 0.00 [−11.25, +11.25] | +2.50 [−10.00, +16.25] | −2.61 [−7.75, +1.83] |
| F16 repeat − F16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +1.25 [0.00, +3.75] | +0.25 [0.00, +0.75] |

Pairwise lost/gained counts for the two calibration contrasts and the replay (relative to the condition being subtracted):

| Contrast | Math | Reasoning | Long ctx | Tools | Instruction | Total lost / gained |
|---|---:|---:|---:|---:|---:|---:|
| K-cal − K-none | 7/14 | 14/21 | 1/0 | 1/10 | 10/7 | 33/52 |
| IQ-cal − IQ-none | 13/7 | 19/17 | 0/0 | 4/13 | 9/8 | 45/45 |
| F16 repeat − F16 | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 | 0/1 |

K calibration increased observed macro accuracy by 3.28 points and IQ calibration by 0.67. Both gained nine net tool passes (+11.25 pp), but the K layout also gained seven net math passes while IQ lost six. Calibration did not improve every suite. The macro intervals for both calibration contrasts and their interaction include zero; the data do not establish a general calibration benefit or a difference between the layouts. The identical-byte reference replay changed one instruction outcome and no other scores (+0.25 pp macro), so even this deterministic-request setting cannot guarantee identical scores. One replay is a limited within-session check rather than a drift bound.

## Measurements

| Condition | File bytes | Packed bits/parameter | Decode tok/s (SD) | Prefill tok/s (SD) | 8k CUDA buffers (MiB) | 32k CUDA buffers (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 3,775,715,232 | 16.0047 | 54.6 (0.9) | 4,203.1 (164.8) | 3,765.7 | 4,077.7 |
| K-none | 1,280,841,632 | 5.3985 | 105.9 (2.0) | 3,547.0 (351.1) | 1,386.4 | 1,698.4 |
| K-cal | 1,280,841,856 | 5.3985 | 105.2 (1.9) | 3,548.8 (372.4) | 1,386.4 | 1,698.4 |
| IQ-none | 1,173,002,144 | 4.9400 | 118.7 (1.0) | 3,760.4 (381.0) | 1,283.6 | 1,595.6 |
| IQ-cal | 1,173,002,368 | 4.9400 | 118.1 (1.0) | 3,939.3 (74.5) | 1,283.6 | 1,595.6 |

The K pair has the same packed bit rate and measured CUDA buffers, and so does the IQ pair. The IQ layout uses 4.94 packed bits/parameter versus K’s 5.40. At the measured 8k context, calibrated IQ uses about 103 MiB less CUDA buffer memory than calibrated K, with 118.1 versus 105.2 decode tokens/s. These are three-repetition throughput benchmarks and recorded startup buffer totals, not end-to-end task latency or full system-memory peaks. The reference repeat was not benchmarked for performance; no KL measurements were part of this design.

## Provenance and limits

The inference source is `336d8432b351bf72d9f66421239345f94e17347e` (tree `d7d08f83557a0edd6b6161ec7d78a671a8ce27b2`), with llama.cpp b13350 (557d16642) and one recorded Tesla T4, 15,360 MiB, driver 580.178.04. All task starts and both buffer probes attest 25/25 loaded layers; throughput requests use `ngl=99`, not independently verified per-layer placement. Fixed reference, K-none, K-cal, IQ-none, IQ-cal, repeat order; 32,768 context, four slots, serialized retrieval, fit off, temperature 0, top_k 1, seed 0, thinking/reasoning off.

The source is [unsloth/Qwen3.5-2B-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae) at the pinned revision (3,775,709,216 bytes). The common F16 artifact is 3,775,715,232 bytes and has the same artifact and packed digest in both reference roles. The fresh matrix uses the pinned training split, 128 chunks of 512 positions (65,536 nominal positions), four threads and 744 GGUF tensor records in the saved importance-matrix header. Within each layout pair, 150 quantized tensors changed, zero nonquantized tensors changed, out of 320 total tensors. Completion and no reported coverage gaps were verified by the runner; these records do not establish universal activation coverage. The two layout assignment/observed hashes, train/source/matrix and exact binary and artifact hashes are preserved in the archive. No compatibility outcome enters these scores.

The archive verifier checks exact numeric rows, provenance pins, counts, paired analysis and canonical encoding. Private regrading and artifact/GPU checks are reported by the runner; public scores alone cannot independently reproduce raw scoring or authenticate hardware observations. This remains one checkpoint, one calibration corpus and two within-layout pairs, one fixed task set and one session. Compatibility previously used these known tasks, so the results are not held out. No causal architecture/size conclusion, equal-bit-rate algorithm comparison, cross-cohort ranking, coding result or predictor refit follows from this experiment.
