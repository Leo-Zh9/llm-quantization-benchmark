# Nemotron 3 Nano 4B: five-suite results

Four conditions from the pinned [community GGUF conversion](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF/tree/8e81be55c5aa3d63bb82b6ceec62d50805d9e1bb) completed the [prospective ladder](nemotron-3-nano-4b-noncoding-runner.md). The upstream model is NVIDIA-Nemotron-3-Nano-4B-BF16, under the NVIDIA Nemotron Open Model License. The reference file was converted from BF16 to F16 for T4; BF16 remains the reference label. The community quantized artifacts name an importance matrix but its calibration provenance is unverified. No model weights are redistributed.

The [original score-only archive](../noncoding-scores/README.md) contains 1,744 outcomes (436 per condition) from completed Kaggle saved version 1. Coding and KL were excluded before grading. This ladder is separate from the historical six-suite dataset and the frozen predictors.

## Accuracy

Counts are correct outcomes. Macro accuracy weights the five suites equally. Retention divides macro accuracy by the reference macro accuracy. Lost and gained count paired flips relative to the reference.

| Quant | Math /120 | Reasoning /120 | Long ctx /36 | Tools /80 | Instruction /80 | Total /436 | Macro | Retention | Lost / gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 100 | 75 | 36 | 77 | 67 | 355 | 85.17% | 100% | 0 / 0 |
| Q8_0 | 98 | 77 | 36 | 76 | 66 | 353 | 84.67% | 99.41% | 7 / 5 |
| Q5_K_M | 101 | 78 | 36 | 76 | 67 | 358 | 85.58% | 100.49% | 8 / 11 |
| Q4_K_M | 99 | 77 | 36 | 75 | 67 | 354 | 84.83% | 99.61% | 10 / 9 |

Q5 gains three net passes, with 19 outcomes changing. Q4 loses just one net pass, also with 19 changes, including two fewer tool-matching passes. In particular, Q5 gains eight reasoning passes but loses five previously correct reasoning items. Net accuracy hides both losses and gains.

All four conditions match the reference outcome on every long-context item. Each condition yields 80 normalized native tool-call rows; this does not mean 80 correct answers or prove every original argument string was valid JSON. Generated tools were never executed.

### Paired differences

Cells show lost/gained items; delta in percentage points [95% paired bootstrap interval]. The 2,000 draws (seed 1234) resample within each suite using the same item indices across conditions. The macro interval weights suites equally. These conditional intervals describe resampling the observed items, not run-to-run uncertainty; they are not multiplicity-adjusted.

| Quant | Math | Reasoning | Long ctx | Tools | Instruction | Macro delta [95% interval] |
|---|---|---|---|---|---|---|
| Q8_0 | 2/0; −1.67 [−4.17, 0.00] | 2/4; +1.67 [−2.50, +5.83] | 0/0; 0.00 [0.00, 0.00] | 1/0; −1.25 [−3.75, 0.00] | 2/1; −1.25 [−6.25, +2.50] | −0.50 [−1.92, +0.83] |
| Q5_K_M | 1/2; +0.83 [−1.67, +3.33] | 5/8; +2.50 [−3.33, +8.33] | 0/0; 0.00 [0.00, 0.00] | 1/0; −1.25 [−3.75, 0.00] | 1/1; 0.00 [−3.75, +3.75] | +0.42 [−1.08, +1.92] |
| Q4_K_M | 3/2; −0.83 [−4.17, +2.50] | 4/6; +1.67 [−3.33, +6.67] | 0/0; 0.00 [0.00, 0.00] | 2/0; −2.50 [−6.25, 0.00] | 1/1; 0.00 [−3.75, +3.75] | −0.33 [−2.00, +1.25] |

All three macro intervals include zero. The observed Q5 gain is not evidence that quantization makes the model generally better, nor do the intervals establish equivalence. The zero-width retrieval intervals arise from identical outcomes on these 36 items, not certainty about other prompts.

## Hardware

| Quant | File (GiB) | Decode tok/s (SD) | Prefill tok/s (SD) | 8k CUDA buffers (MiB) | 32k CUDA buffers (MiB) |
|---|---:|---:|---:|---:|---:|
| BF16 | 7.411 | 26.1 (1.1) | 2,159.3 (17.9) | 7,126.4 | 7,534.4 |
| Q8_0 | 3.943 | 40.7 (1.2) | 1,768.9 (12.6) | 3,942.5 | 4,350.5 |
| Q5_K_M | 2.943 | 49.4 (1.2) | 1,691.3 (1.5) | 3,040.6 | 3,448.6 |
| Q4_K_M | 2.701 | 48.9 (1.0) | 1,760.2 (10.2) | 2,817.8 | 3,225.8 |

On this T4, Q5 decodes 1.89× as fast as the reference while using 57.3% lower measured CUDA buffer totals at 8k (54.2% lower at 32k). Q4 saves another 222.8 MiB at either context and has slightly lower observed decode throughput than Q5 (48.9 versus 49.4 tok/s). No direct paired Q5–Q4 quality contrast or throughput significance test was preregistered. All three quantized conditions prefill more slowly than the reference.

The hardware rows use pp512/tg128 microbenchmarks (three repetitions per condition) and startup CUDA buffer totals, not end-to-end task latency or peak VRAM. The runner records the same physical Tesla T4 and 43/43 offloaded layers on each task server and both memory probes per condition. The throughput request uses `ngl=99`; its placement is not independently attested. KL was not measured.

## Provenance and limits

Execution source: `a761b5ccc799e2e618107d42b6508c9b5a472101` (tree `8e1e888be769ecb29070f24ce72f8f653fd80a98`), llama.cpp b13350 (557d16642), Tesla T4 (15,360 MiB reported), driver 580.178.04. Task context 32,768, four slots, temperature 0, top_k 1, seed 0, reasoning and thinking off; long-context requests run serially. The archive records model and binary pins, the converted reference, frozen inputs/scorers, compatibility prerequisite and measurement receipts.

The archive verifier recomputes the score arithmetic, paired counts and intervals from exact numeric rows, and checks the provenance schema and pins. The runner reports private regrading and hardware checks; the derivative alone cannot independently regrade responses or authenticate hardware observations. One ladder on fixed tasks and one session, without a reference replay, cannot distinguish all quantization effects from recipe and run-order effects. No coding, KL, cross-cohort ranking, predictor refit or general equivalence claim is supported.
