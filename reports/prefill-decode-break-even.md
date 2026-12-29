# When does faster decoding offset slower prefill?

A quantized model can process output tokens faster while processing input tokens more slowly. The [generation-length study](generation-length.md) already shows that generating more tokens can erase a synthetic decode speedup. This analysis holds input and output token counts equal within each checkpoint instead, asking when the measured phase rates favor a smaller quant.

## Method

Use the exact public T4 speed JSON files from the six original serial six-suite checkpoints (Gemma E2B/E4B, Llama 3B, Ministral 3B and Qwen 2B/4B serial; [comparison](comparing-models.md)). Separately use the verified five-suite [Qwen3 1.7B, EXAONE and Nemotron score-only archives](../noncoding-scores/README.md). Exclude the parallel historical Qwen run, newer six-suite cohort and controlled Qwen calibration study. Compare the fixed three pairs **BF16 → Q4_K_M**, **BF16 → Q5_K_M** and **Q5_K_M → Q4_K_M** for every checkpoint. BF16 references were converted to F16 for this runtime.

For the same hypothetical P input tokens and D output tokens, compute a separate-phase time illustration from measured pp512 and tg128 rates:

`T(P,D) = P / pp512 + D / tg128`

Let A be the comparator and B the candidate. Define the exact change in phase costs `d_p = 1/pp_B − 1/pp_A` and `d_t = 1/tg_B − 1/tg_A`. For P = 1,000, opposite strict signs give the positive completion-token threshold `D* = −1,000 × d_p / d_t`. B is faster above it if decode favors B, or below it if prefill favors B. At the threshold the illustration ties. If the signs agree, one format dominates both phases (weak dominance allows equality in one phase); equal rates in both phases tie everywhere. Equal decode rates do not create a division by zero or a spurious threshold. Use fixed D = 1, 10, 100 and 1,000 as ratio sensitivities, not representative production workloads. Speed ratio is comparator time divided by candidate time (>1 favors the candidate).

Keep the benchmark's reported standard deviations as a sensitivity, not inference: allow each of the four phase rates to vary in a hypothetical mean ± one recorded SD rectangle. This is a deterministic worst/best-coordinate calculation, not an assumption that rates are independent random variables, not a confidence interval, and not a simultaneous probability statement. Only give a finite crossing range if all corner cases have the same strictly positive crossing orientation; otherwise report phase ambiguity. If any rate's lower bound is nonpositive, the rectangle is unavailable. At each fixed ratio give the complete corner range of speed ratios. Those extrema are valid within the chosen rectangle because each rate contributes monotonically to its format's time; exact rational arithmetic avoids near-zero rounding errors in crossover signs. Repeat-run variance and correlations are not identified by the available published summary means/SDs.

## Findings

- **Original six serial checkpoints:** Q4 and Q5 both improve each phase on the two Gemma checkpoints. On the other four, prefill is slower and decode faster; Q4 has point thresholds of roughly 5.1–8.3 output tokens per hypothetical 1,000 input tokens. At the 10-token scenario Q5 is still slower than the reference on Qwen 2B using the point estimates. At the 100 and 1,000 scenarios both quant candidates beat all six references throughout the chosen one-SD rectangles.
- **Smaller is not automatically faster:** versus Q5, Q4 is strictly slower in both measured phases for Gemma E4B, Llama 3B and Ministral 3B, even within the one-SD rectangles. At the 100 and 1,000 scenarios Q5 is favored in those three and Q4 is favored in the other three throughout the rectangles. File size, measured buffers and accuracy remain different selection criteria; this is not a format recommendation.
- **Five-suite publisher ladders:** Q4 and Q5 both have slower prefill and faster decode relative to the reference, across all three rectangles. Both are slower than all three references at the one-token scenario and faster at 100 and 1,000 throughout the rectangles. Q4 versus Q5 on Nemotron illustrates the reverse tradeoff: the point threshold is 111.816 output tokens per 1,000 prompt tokens (Q4 faster below), but the uncertain decode-rate gap makes the phase classification ambiguous under the rectangle. Q4 is favored at 1 and 10, while even the direction of its illustrative timing difference is ambiguous at 100 and 1,000. On EXAONE, Q4 versus Q5 has a point crossover of 15.761 and similarly ambiguous phase classification, although the 100 and 1,000 scenarios favor Q4 across the rectangle. Qwen3 1.7B Q4 dominates Q5 in both measured phases throughout the rectangle.

These are distinct within-checkpoint timing comparisons, not independent evidence pooled across model families. They show why a decode-only speed number cannot determine an equal-token time even before quality, output length, memory or application overhead are considered.

## Limits

The two phase rates are stand-alone pp512/tg128 microbenchmarks, not measurements of a combined request. The additive calculation assumes constant phase rates and equal token counts. It does not measure or predict end-to-end latency, time to first token, long-context prefill behavior, generation lengths, multi-request scheduling, caching, or throughput at another context or device. Input/output tokens need not have the same semantics across checkpoints; we compare within a checkpoint only. The one-SD ranges are arithmetic scenarios from recorded benchmark dispersions, not observed request-time ranges. The throughput command requested 99 GPU layers; throughput placement itself is not independently attested. Nothing here estimates a causal effect on accuracy or treats the two suites as equivalent. See the checkpoint reports, [recommendation-stability study](recommendation-stability.md), and [workload-priority choice study](workload-priority-choice.md) for the separate accuracy, uncertainty and memory dimensions.

## Reproduce

Run `python -m qrc.phase_break_even` from the repository root. The fixed data source is public commit `8a4381104b14c64388554dbdabe02156281828d2`, tree `15bfcacf67d8e438818b855a492bf41661c43a5d`. The script checks all 18 historical speed JSON byte hashes (unchanged historical results subtree `d51526c3fb7baf6e31f758e038329feae0f6c4a7`), and reuses the exact three source/archive pins and strict score-only verifier used by the [loss-overlap analysis](noncoding-loss-overlap.md). No raw responses or additional runs are read or generated.

In the phase tables, phase labels and signs refer to the candidate relative to its comparator, and thresholds use completion tokens per 1,000 prompt tokens. In the scenario tables, every cell is comparator→candidate illustrative seconds / speed ratio [one-SD corner ratio range]. **C** means candidate faster throughout the rectangle; **R** comparator faster throughout; **?** not distinguished throughout it; **=** exact tie. Signs are calculated before rounding.

<!-- BEGIN GENERATED TABLES -->
### Original six-suite serial

| Checkpoint | Comparator → candidate | Prefill / decode | Point phase | One-SD phase |
|---|---|---|---|---|
| gemma-4-e2b-it | BF16 → Q4_K_M | faster / faster | Candidate dominates | Candidate dominates |
| gemma-4-e2b-it | BF16 → Q5_K_M | faster / faster | Candidate dominates | Candidate dominates |
| gemma-4-e2b-it | Q5_K_M → Q4_K_M | faster / faster | Candidate dominates | Ambiguous |
| gemma-4-e4b-it | BF16 → Q4_K_M | faster / faster | Candidate dominates | Candidate dominates |
| gemma-4-e4b-it | BF16 → Q5_K_M | faster / faster | Candidate dominates | Candidate dominates |
| gemma-4-e4b-it | Q5_K_M → Q4_K_M | slower / slower | Comparator dominates | Comparator dominates |
| llama-3.2-3b-instruct | BF16 → Q4_K_M | slower / faster | Candidate faster above 5.083 | Candidate faster above 3.805–6.584 |
| llama-3.2-3b-instruct | BF16 → Q5_K_M | slower / faster | Candidate faster above 1.462 | Candidate faster above 0.859–2.102 |
| llama-3.2-3b-instruct | Q5_K_M → Q4_K_M | slower / slower | Comparator dominates | Comparator dominates |
| ministral-3-3b-instruct-2512 | BF16 → Q4_K_M | slower / faster | Candidate faster above 6.399 | Candidate faster above 5.833–7.015 |
| ministral-3-3b-instruct-2512 | BF16 → Q5_K_M | slower / faster | Candidate faster above 4.610 | Candidate faster above 4.095–5.151 |
| ministral-3-3b-instruct-2512 | Q5_K_M → Q4_K_M | slower / slower | Comparator dominates | Comparator dominates |
| qwen3.5-2b | BF16 → Q4_K_M | slower / faster | Candidate faster above 8.348 | Ambiguous |
| qwen3.5-2b | BF16 → Q5_K_M | slower / faster | Candidate faster above 11.039 | Ambiguous |
| qwen3.5-2b | Q5_K_M → Q4_K_M | faster / faster | Candidate dominates | Ambiguous |
| qwen3.5-4b-serial | BF16 → Q4_K_M | slower / faster | Candidate faster above 5.605 | Candidate faster above 5.128–6.103 |
| qwen3.5-4b-serial | BF16 → Q5_K_M | slower / faster | Candidate faster above 6.394 | Candidate faster above 6.202–6.590 |
| qwen3.5-4b-serial | Q5_K_M → Q4_K_M | faster / faster | Candidate dominates | Ambiguous |

| Checkpoint | Comparator → candidate | 1 | 10 | 100 | 1,000 |
|---|---|---|---|---|---|
| gemma-4-e2b-it | BF16 → Q4_K_M | 0.288→0.176 / 1.635 [1.179, 2.176] C | 0.500→0.268 / 1.861 [1.502, 2.225] C | 2.617→1.192 / 2.195 [2.083, 2.286] C | 23.794→10.433 / 2.281 [2.258, 2.300] C |
| gemma-4-e2b-it | BF16 → Q5_K_M | 0.288→0.212 / 1.360 [1.097, 1.677] C | 0.500→0.310 / 1.613 [1.401, 1.845] C | 2.617→1.292 / 2.025 [1.953, 2.094] C | 23.794→11.118 / 2.140 [2.121, 2.159] C |
| gemma-4-e2b-it | Q5_K_M → Q4_K_M | 0.212→0.176 / 1.202 [0.844, 1.652] ? | 0.310→0.268 / 1.154 [0.907, 1.426] ? | 1.292→1.192 / 1.084 [1.019, 1.142] C | 11.118→10.433 / 1.066 [1.053, 1.077] C |
| gemma-4-e4b-it | BF16 → Q4_K_M | 0.916→0.393 / 2.330 [2.213, 2.460] C | 1.289→0.582 / 2.216 [2.115, 2.326] C | 5.024→2.469 / 2.035 [1.963, 2.110] C | 42.368→21.336 / 1.986 [1.923, 2.050] C |
| gemma-4-e4b-it | BF16 → Q5_K_M | 0.916→0.361 / 2.534 [2.406, 2.676] C | 1.289→0.537 / 2.400 [2.302, 2.508] C | 5.024→2.295 / 2.189 [2.140, 2.240] C | 42.368→19.873 / 2.132 [2.097, 2.168] C |
| gemma-4-e4b-it | Q5_K_M → Q4_K_M | 0.361→0.393 / 0.919 [0.912, 0.927] R | 0.537→0.582 / 0.923 [0.907, 0.940] R | 2.295→2.469 / 0.930 [0.898, 0.962] R | 19.873→21.336 / 0.931 [0.896, 0.968] R |
| llama-3.2-3b-instruct | BF16 → Q4_K_M | 0.377→0.422 / 0.892 [0.866, 0.918] R | 0.630→0.575 / 1.096 [1.060, 1.133] C | 3.165→2.100 / 1.507 [1.445, 1.571] C | 28.517→17.355 / 1.643 [1.571, 1.718] C |
| llama-3.2-3b-instruct | BF16 → Q5_K_M | 0.377→0.384 / 0.981 [0.958, 1.006] ? | 0.630→0.499 / 1.263 [1.231, 1.296] C | 3.165→1.651 / 1.917 [1.863, 1.973] C | 28.517→13.175 / 2.165 [2.101, 2.230] C |
| llama-3.2-3b-instruct | Q5_K_M → Q4_K_M | 0.384→0.422 / 0.908 [0.896, 0.921] R | 0.499→0.575 / 0.868 [0.851, 0.885] R | 1.651→2.100 / 0.786 [0.762, 0.811] R | 13.175→17.355 / 0.759 [0.733, 0.786] R |
| ministral-3-3b-instruct-2512 | BF16 → Q4_K_M | 0.368→0.449 / 0.819 [0.808, 0.831] R | 0.642→0.588 / 1.092 [1.072, 1.112] C | 3.386→1.979 / 1.711 [1.663, 1.759] C | 30.825→15.889 / 1.940 [1.879, 2.002] C |
| ministral-3-3b-instruct-2512 | BF16 → Q5_K_M | 0.368→0.424 / 0.867 [0.852, 0.882] R | 0.642→0.558 / 1.151 [1.131, 1.172] C | 3.386→1.893 / 1.789 [1.755, 1.823] C | 30.825→15.246 / 2.022 [1.983, 2.061] C |
| ministral-3-3b-instruct-2512 | Q5_K_M → Q4_K_M | 0.424→0.449 / 0.945 [0.936, 0.954] R | 0.558→0.588 / 0.949 [0.934, 0.963] R | 1.893→1.979 / 0.957 [0.930, 0.984] R | 15.246→15.889 / 0.960 [0.928, 0.991] R |
| qwen3.5-2b | BF16 → Q4_K_M | 0.252→0.299 / 0.842 [0.686, 1.046] ? | 0.401→0.391 / 1.027 [0.888, 1.200] ? | 1.891→1.302 / 1.452 [1.375, 1.536] C | 16.792→10.421 / 1.611 [1.568, 1.656] C |
| qwen3.5-2b | BF16 → Q5_K_M | 0.252→0.307 / 0.821 [0.666, 1.023] ? | 0.401→0.407 / 0.986 [0.850, 1.154] ? | 1.891→1.405 / 1.346 [1.275, 1.425] C | 16.792→11.382 / 1.475 [1.434, 1.517] C |
| qwen3.5-2b | Q5_K_M → Q4_K_M | 0.307→0.299 / 1.026 [0.869, 1.212] ? | 0.407→0.391 / 1.042 [0.910, 1.193] ? | 1.405→1.302 / 1.078 [1.011, 1.150] C | 11.382→10.421 / 1.092 [1.051, 1.135] C |
| qwen3.5-4b-serial | BF16 → Q4_K_M | 0.518→0.604 / 0.858 [0.846, 0.869] R | 0.836→0.754 / 1.109 [1.094, 1.123] C | 4.016→2.254 / 1.782 [1.762, 1.802] C | 35.819→17.254 / 2.076 [2.055, 2.097] C |
| qwen3.5-4b-serial | BF16 → Q5_K_M | 0.518→0.609 / 0.851 [0.848, 0.855] R | 0.836→0.776 / 1.078 [1.073, 1.083] C | 4.016→2.446 / 1.642 [1.634, 1.651] C | 35.819→19.143 / 1.871 [1.861, 1.881] C |
| qwen3.5-4b-serial | Q5_K_M → Q4_K_M | 0.609→0.604 / 1.008 [0.993, 1.022] ? | 0.776→0.754 / 1.029 [1.015, 1.042] C | 2.446→2.254 / 1.085 [1.074, 1.096] C | 19.143→17.254 / 1.109 [1.100, 1.119] C |

### Five-suite publisher ladders

| Checkpoint | Comparator → candidate | Prefill / decode | Point phase | One-SD phase |
|---|---|---|---|---|
| qwen3-1.7b | BF16 → Q4_K_M | slower / faster | Candidate faster above 3.872 | Candidate faster above 1.402–6.184 |
| qwen3-1.7b | BF16 → Q5_K_M | slower / faster | Candidate faster above 5.410 | Candidate faster above 2.733–7.929 |
| qwen3-1.7b | Q5_K_M → Q4_K_M | faster / faster | Candidate dominates | Candidate dominates |
| exaone4-1.2b | BF16 → Q4_K_M | slower / faster | Candidate faster above 7.748 | Candidate faster above 3.603–12.257 |
| exaone4-1.2b | BF16 → Q5_K_M | slower / faster | Candidate faster above 6.994 | Candidate faster above 4.460–9.463 |
| exaone4-1.2b | Q5_K_M → Q4_K_M | slower / faster | Candidate faster above 15.761 | Ambiguous |
| nemotron-3-nano-4b | BF16 → Q4_K_M | slower / faster | Candidate faster above 5.878 | Candidate faster above 4.903–7.057 |
| nemotron-3-nano-4b | BF16 → Q5_K_M | slower / faster | Candidate faster above 7.091 | Candidate faster above 6.115–8.271 |
| nemotron-3-nano-4b | Q5_K_M → Q4_K_M | faster / slower | Candidate faster below 111.816 | Ambiguous |

| Checkpoint | Comparator → candidate | 1 | 10 | 100 | 1,000 |
|---|---|---|---|---|---|
| qwen3-1.7b | BF16 → Q4_K_M | 0.206→0.228 / 0.902 [0.831, 0.986] R | 0.348→0.300 / 1.158 [1.095, 1.230] C | 1.767→1.023 / 1.727 [1.687, 1.771] C | 15.963→8.252 / 1.934 [1.904, 1.966] C |
| qwen3-1.7b | BF16 → Q5_K_M | 0.206→0.237 / 0.869 [0.803, 0.946] R | 0.348→0.315 / 1.102 [1.044, 1.168] C | 1.767→1.103 / 1.601 [1.563, 1.642] C | 15.963→8.984 / 1.777 [1.746, 1.808] C |
| qwen3-1.7b | Q5_K_M → Q4_K_M | 0.237→0.228 / 1.038 [1.013, 1.064] C | 0.315→0.300 / 1.051 [1.028, 1.074] C | 1.103→1.023 / 1.079 [1.062, 1.095] C | 8.984→8.252 / 1.089 [1.075, 1.103] C |
| exaone4-1.2b | BF16 → Q4_K_M | 0.169→0.208 / 0.814 [0.719, 0.921] R | 0.281→0.268 / 1.048 [0.956, 1.148] ? | 1.399→0.871 / 1.606 [1.547, 1.666] C | 12.579→6.903 / 1.822 [1.787, 1.858] C |
| exaone4-1.2b | BF16 → Q5_K_M | 0.169→0.200 / 0.844 [0.789, 0.906] R | 0.281→0.265 / 1.059 [1.010, 1.114] C | 1.399→0.913 / 1.533 [1.498, 1.569] C | 12.579→7.387 / 1.703 [1.674, 1.732] C |
| exaone4-1.2b | Q5_K_M → Q4_K_M | 0.200→0.208 / 0.965 [0.893, 1.038] ? | 0.265→0.268 / 0.989 [0.930, 1.049] ? | 0.913→0.871 / 1.048 [1.020, 1.074] C | 7.387→6.903 / 1.070 [1.056, 1.084] C |
| nemotron-3-nano-4b | BF16 → Q4_K_M | 0.501→0.589 / 0.852 [0.838, 0.867] R | 0.846→0.773 / 1.095 [1.060, 1.133] C | 4.295→2.613 / 1.643 [1.555, 1.739] C | 38.777→21.018 / 1.845 [1.736, 1.964] C |
| nemotron-3-nano-4b | BF16 → Q5_K_M | 0.501→0.612 / 0.820 [0.810, 0.830] R | 0.846→0.794 / 1.066 [1.035, 1.100] C | 4.295→2.616 / 1.642 [1.551, 1.740] C | 38.777→20.834 / 1.861 [1.744, 1.988] C |
| nemotron-3-nano-4b | Q5_K_M → Q4_K_M | 0.612→0.589 / 1.039 [1.031, 1.047] C | 0.794→0.773 / 1.027 [1.010, 1.044] C | 2.616→2.613 / 1.001 [0.965, 1.038] ? | 20.834→21.018 / 0.991 [0.949, 1.036] ? |

<!-- END GENERATED TABLES -->
