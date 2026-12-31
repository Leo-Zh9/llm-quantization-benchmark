# K2-Horizon 0.9B: five-suite results

The [official K2-Horizon GGUFs](https://huggingface.co/IFM/K2-Horizon-0.9B-GGUF/tree/8935f25e917bdae94fb0878ca73811cf5503ffd1) completed the separate [compatibility gate](k2-horizon-0.9b-compatibility.md) and a [private Kaggle version 1](https://www.kaggle.com/code/leozh9/k2-horizon-five-suite/1) grading run. The publisher licenses the model under Apache-2.0. The BF16 reference was converted to F16; the reference label denotes the source precision. No weights are redistributed.

The [score-only archive](../noncoding-scores/k2-horizon-0.9b-noncoding-v1-scores.zip) contains 1,744 outcomes, 436 per condition. Coding and KL were excluded. This is a separate five-suite cohort, not part of the historical six-suite dataset or frozen predictors.

## Accuracy

Macro accuracy weights the five suites equally. Retention divides macro accuracy by the reference macro accuracy. Lost and gained are paired changes relative to the reference.

| Quant | Math /120 | Reasoning /120 | Long ctx /36 | Tools /80 | Instruction /80 | Total /436 | Macro | Retention | Lost / gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 79 | 53 | 33 | 73 | 45 | 283 | 69.83% | 100.00% | 0 / 0 |
| Q8_0 | 76 | 57 | 33 | 72 | 39 | 277 | 68.25% | 97.73% | 25 / 19 |
| Q5_K_M | 77 | 55 | 33 | 69 | 37 | 271 | 66.83% | 95.70% | 47 / 35 |
| Q4_K_M | 75 | 59 | 32 | 50 | 42 | 258 | 63.11% | 90.37% | 68 / 43 |

Q4 lost 17 math passes and gained 13, and lost 24 tool passes while gaining one. The net reasoning gain does not offset the tool regression. Normalized native JSON counts were 79, 79, 78 and 59 respectively; these are not correctness counts. Q4 scored 50/80 on tools versus 73/80 for the reference (−28.75 points). No generated tool was executed.

### Paired differences

| Quant | Macro delta, percentage points [95% interval] |
|---|---:|
| Q8_0 | -1.58 [-4.00, +0.67] |
| Q5_K_M | -3.00 [-6.58, +0.50] |
| Q4_K_M | -6.72 [-11.14, -2.47] |

The 2,000 paired bootstrap draws (seed 1234) resample within suites using the same item indices across conditions. Intervals describe resampling these observed items, not run-to-run uncertainty; they are not multiplicity-adjusted. Q4 shows a negative macro difference in this run. Intervals spanning zero do not establish equivalence.

## Hardware

| Quant | File (GiB) | Decode tok/s (SD) | Prefill tok/s (SD) | 8k CUDA buffers (MiB) | 32k CUDA buffers (MiB) |
|---|---:|---:|---:|---:|---:|
| BF16 | 2.011 | 93.7 (0.5) | 7892.5 (292.7) | 2369.6 | 3737.6 |
| Q8_0 | 1.070 | 149.6 (0.4) | 6066.7 (498.4) | 1493.9 | 2861.8 |
| Q5_K_M | 0.720 | 184.4 (0.5) | 6167.4 (419.3) | 1171.4 | 2539.4 |
| Q4_K_M | 0.620 | 199.1 (0.8) | 6367.7 (670.4) | 1080.8 | 2448.8 |

Q5 decoded 1.97× as fast as the reference and used 50.6% fewer measured CUDA buffer MiB at 8k. Q4 decoded faster still, but had lower macro accuracy. All quantized formats had slower observed prefill than the reference. These are pp512/tg128 microbenchmarks and startup buffer totals, not end-to-end latency or peak VRAM. No throughput significance test was preregistered.

## Provenance and limits

Execution source `a6737cd3feae08f00ac91b2de232ddd4ef5de831` (tree `6008a5de1e0af6db662f15171174f4f392238c36`), llama.cpp b13350, Tesla T4 (15,360 MiB reported), driver 580.178.04. Task context 32,768, four slots, temperature 0, top_k 1, seed 0, reasoning and thinking off; long-context requests serial. The runner records 29/29 offloaded layers on task servers and both memory probes for every condition. Throughput requested ngl=99 but placement was not independently attested.

The verifier recomputes scores and intervals from fixed numeric rows and validates provenance pins. The runner reports private regrading and hardware checks; the archive alone cannot independently regrade responses or authenticate hardware. One ladder without a reference replay cannot isolate every run-order or recipe effect. No cross-cohort ranking, predictor refit, or general equivalence claim follows.
