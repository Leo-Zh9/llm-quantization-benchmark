# EXAONE 4.0 1.2B: five-suite results

Four conditions from the [official EXAONE GGUF revision](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF/tree/162446400ea4596377a3ce1d3ddffa32971af0a6) completed the [preregistered ladder](exaone4-1.2b-noncoding-runner.md). The publisher BF16 file was converted to F16 for T4; BF16 remains the reference label. The model uses the EXAONE AI Model License Agreement 1.2 - NC; these results are for noncommercial research. No model weights are redistributed.

The [original score-only archive](../noncoding-scores/README.md) contains 1,744 outcomes (436 per condition) from a completed Kaggle saved version 1. Coding and KL were excluded before grading. This ladder is separate from the historical six-suite dataset and the frozen predictors.

## Accuracy

Counts are correct outcomes. Macro accuracy weights all five suites equally. Retention divides macro accuracy by the reference macro accuracy. Lost and gained count paired flips relative to the reference.

| Quant | Math /120 | Reasoning /120 | Long ctx /36 | Tools /80 | Instruction /80 | Total /436 | Macro | Retention | Lost / gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 98 | 80 | 36 | 73 | 62 | 349 | 83.42% | 100% | 0 / 0 |
| Q8_0 | 101 | 79 | 36 | 73 | 62 | 351 | 83.75% | 100.40% | 12 / 14 |
| Q5_K_M | 100 | 75 | 36 | 73 | 63 | 347 | 83.17% | 99.70% | 19 / 17 |
| Q4_K_M | 94 | 81 | 36 | 73 | 58 | 342 | 81.92% | 98.20% | 24 / 17 |

Q5 loses two net passes, but 36 outcomes flip. It loses five net reasoning passes (12 lost, seven gained). Q4 loses seven net passes, including four each in math and instruction following, while gaining one reasoning pass. The reasoning gains and losses do not establish a monotonic precision effect.

All four conditions match the reference outcome on every long-context and tool item. The 80 normalized native tool-call rows per condition are not 80 correct answers, nor proof that every original argument string was valid JSON. The tool matcher scores 73 correct in each condition; generated tools were never executed.

### Paired differences

Cells show lost/gained items; delta in percentage points [95% paired bootstrap interval]. The 2,000 draws (seed 1234) resample within each suite using the same item indices across conditions. The macro interval weights suites equally. These conditional intervals describe resampling the observed items, not run-to-run uncertainty; they are not multiplicity-adjusted.

| Quant | Math | Reasoning | Long ctx | Tools | Instruction | Macro delta [95% interval] |
|---|---|---|---|---|---|---|
| Q8_0 | 2/5; +2.50 [−1.67, +6.67] | 7/6; −0.83 [−6.67, +5.00] | 0/0; 0.00 [0.00, 0.00] | 0/0; 0.00 [0.00, 0.00] | 3/3; 0.00 [−6.25, +6.25] | +0.33 [−1.67, +2.17] |
| Q5_K_M | 4/6; +1.67 [−3.33, +6.67] | 12/7; −4.17 [−11.67, +2.50] | 0/0; 0.00 [0.00, 0.00] | 0/0; 0.00 [0.00, 0.00] | 3/4; +1.25 [−5.00, +7.50] | −0.25 [−2.33, +1.83] |
| Q4_K_M | 9/5; −3.33 [−9.17, +2.50] | 10/11; +0.83 [−6.67, +8.33] | 0/0; 0.00 [0.00, 0.00] | 0/0; 0.00 [0.00, 0.00] | 5/1; −5.00 [−11.25, 0.00] | −1.50 [−3.75, +0.75] |

All three macro intervals include zero; neither the observed Q8 gain nor the Q5 and Q4 losses establish a general improvement or degradation. The zero-width retrieval and tool intervals arise from identical observed outcomes, not certainty about other prompts.

## Hardware

| Quant | File (GiB) | Decode tok/s (SD) | Prefill tok/s (SD) | 8k CUDA buffers (MiB) | 32k CUDA buffers (MiB) |
|---|---:|---:|---:|---:|---:|
| BF16 | 2.387 | 80.5 (0.9) | 6,385.0 (401.3) | 2,960.5 | 4,424.5 |
| Q8_0 | 1.270 | 119.0 (0.6) | 5,413.2 (68.2) | 1,816.8 | 3,280.8 |
| Q5_K_M | 0.866 | 139.0 (0.7) | 5,176.4 (53.1) | 1,402.5 | 2,866.6 |
| Q4_K_M | 0.757 | 149.2 (0.9) | 4,976.7 (331.7) | 1,290.8 | 2,754.8 |

On this T4, Q5 decodes 1.73× as fast as the reference while using 52.6% lower measured CUDA buffer totals at 8k (35.2% lower at 32k). Q4 reaches 1.85× and saves another 111.7 MiB at 8k, with a further observed macro loss of 1.25 points relative to Q5. No direct paired Q5–Q4 contrast was preregistered. All three quantized conditions prefill more slowly than the reference.

The hardware rows use pp512/tg128 microbenchmarks (three repetitions per condition) and startup CUDA buffer totals, not end-to-end task latency or peak VRAM. The runner records the same physical Tesla T4 and 31/31 offloaded layers on each task server and both memory probes per condition. The throughput request uses `ngl=99`; its placement is not independently attested. KL was not measured.

## Provenance and limits

Execution source: `23ad8da17761f7accf2a0aefb0f8b8cff65ff22d` (tree `145f539398cbf33714dd75cd6404e7d5553d7fbb`), llama.cpp b13350 (557d16642), Tesla T4 (15,360 MiB reported), driver 580.178.04. Task context 32,768, four slots, fit enabled, temperature 0, top_k 1, seed 0, reasoning and thinking off; long-context requests run serially. The archive records model and binary pins, the converted reference, frozen inputs/scorers, compatibility prerequisite and measurement receipts.

The archive verifier recomputes the score arithmetic, paired counts and intervals from its exact numeric rows, and checks the provenance schema and pins. The runner reports private regrading and hardware checks; the derivative alone cannot independently regrade responses or authenticate the hardware observations. One ladder on fixed tasks and one session, without a reference replay, cannot distinguish all quantization effects from recipe and run-order effects. No coding, KL, cross-cohort ranking, predictor refit or general equivalence claim is supported.
