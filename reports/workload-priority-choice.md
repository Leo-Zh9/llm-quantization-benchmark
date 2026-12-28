# Does workload priority change the quantization choice?

## Fixed analysis plan

Use the existing validated public score-only cohort (five checkpoints, 28 variants, 14,448 outcomes), not the earlier raw-response development cohort, historic concurrent Qwen, or new five-suite study. Quant choice is **within each checkpoint**; its published candidate set is fixed (all twelve variants for Qwen 0.8B and all four for the others). This retrospective decision exercise does not train or test a predictor. The three independently evaluated families and Qwen same-family extension remain separate in interpretation.

The scenarios are explicit illustrative workload weights in original suite order (coding, math, reasoning, long context, tools, instructions). Weighted absolute accuracy is the weighted mean of six exact suite pass fractions, not a ratio to the reference and not a claim about actual user task frequencies.

- Balanced: `(1,1,1,1,1,1)`.
- Code/numeric: `(3,3,3,1,1,1)` (75% combined weight on coding, math, reasoning).
- Tool/document: `(1,1,1,3,3,3)` (75% combined weight on long context, tools, instructions).

Evaluate recorded 8k and 32k CUDA buffer totals separately at illustrative binary budgets 2 and 4 GiB, with the earlier recommendation rule's fixed 512 MiB headroom. This is a measured-buffer eligibility test, not a total-memory or hardware fit guarantee. The 8k budget analysis still uses the original 32k task benchmark, including long-context tasks; it does not establish that those prompts fit into 8k context. Keep the same actual task data, rather than dropping longer tasks after looking at results.

Among eligible variants, find the highest weighted absolute accuracy. Select the fastest recorded `tg128` (decode tok/s) among candidates no more than 1 absolute percentage point below the best. Break exact throughput ties by lower measured buffers at that context, then lower variant ID. No candidate means no recommendation. Fixed measured speed/memory, not assumed monotonic with bit width. Record weighted accuracy, best gap, memory, and decode speed of selected candidates; prefill and throughput SD are available from the manifest but not part of this rule, so it does not optimize those quantities.

For each context/budget/model and scenario report the chosen variant. For specialized weights report the optimal weighted accuracy minus the balanced-rule choice's accuracy under those same weights, so a different pick is not confused with a large quality advantage. Resample items within suites with 2,000 shared paired draws, seed 1234, keep memory and speed fixed, and report the fraction of draws in which the specialized selected quant differs from the balanced selected quant. This measures item-mix sensitivity, conditional on the fixed measured model/variant set and hypothetical scenario; not a probability of winning on real tasks or repeat runs. Report all 20 model/context/budget cases, including none-fitting cases, and both specialized weights. Count changed choices descriptively; duplicated candidate sets and models are not independent. All prior recommendation, retention and independent-family reports remain unchanged.

## Findings

Workload reweighting changes the point-estimate choice in **4 of 36 eligible specialized-scenario comparisons**, all from Granite 1B. Two of the 20 context/budget/model cases have no eligible variant (Granite Micro at 2 GiB). The 18 fitting cases are not 18 independent experiments; some have identical candidate sets. These scenarios suggest that a balanced rule is often a reasonable starting point under the tested constraints, not that every user should use it.

- Granite 1B is the useful exception. At 2 GiB, the balanced and tool/document rules select Q4_K_M; code/numeric selects Q5_K_M and avoids 1.64 weighted accuracy points of regret. Both fit the measured-buffer rule at each context; Q5 uses 1,169/1,385 MiB versus Q4's 1,029/1,245 MiB and observed decoding is 125.3 versus 126.3 tok/s. The throughput difference is not a repeated-run significance result. At 4 GiB, balanced/code select Q8_0 while tool/document selects Q4_K_M; the latter has only 0.31 points of optimal-quality advantage over the balanced pick but measured decode 126.3 versus 95.6 tok/s on this T4.
- Changing context budget can matter even when changing weights does not. MiniCPM5 at 2 GiB selects Q8_0 for 8k buffers (1,134 + 512 MiB) but Q5_K_M for 32k (Q8 1,734 + 512 exceeds 2 GiB; Q5 1,456 + 512 fits). This is a buffer measurement, not a test of which prompts fit.
- The sampled-item choice is sometimes less stable than the point estimates. For Granite 1B 4 GiB, specialized tool/document and balanced picks differ in 54.25% of the paired item draws. For LFM 4 GiB, those picks agree at the point estimate but differ in 32.90% of draws. Report these as sensitivity to the existing item mix, not confidence of production performance. No model selection across families, new predictor, or universal quant recommendation follows.

Compared with the earlier [recommendation-stability](recommendation-stability.md) study, this analysis uses the newer numeric-only cohort, absolute weighted accuracy instead of retention, explicit workload mixtures instead of a fixed equal-suite rule, and measured decode speed instead of minimum file size. Compared with [retention decomposition](score-retention-analysis.md), it answers a within-checkpoint decision question under a chosen resource constraint rather than diagnosing paired failures. It cannot estimate end-to-end latency, generation lengths, actual process memory, device-specific fit or deployment quality outside these measurements. Speed SD is recorded from the original benchmark repetitions; neither the choice rule nor bootstrap models speed uncertainty or prefill-to-decode tradeoffs.

## Reproduce

Run `python -m qrc.workload_choice` from the repository root. The script validates the fixed score-only manifest and all outcome bytes with the earlier score-retention validator, then uses exact suite counts and numeric resource measurements. The underlying score tree is `dff234dd66b7a53b726c59e36bf7c5cd89b357cd`; the prior analysis source is public commit `5b3d0cfdfa84c79f8399d9574c29d04d0b9f8b51`. No raw generated response is needed. All candidate conditions and both specialized scenarios follow; point-estimate accuracy gaps and balanced regrets are absolute percentage points.

<!-- BEGIN GENERATED TABLES -->
| Checkpoint | Context | Budget | Eligible | Balanced (accuracy%; gap pp) | Code/numeric (accuracy%; gap pp; balanced regret pp; changed draws%) | Tool/document (same metrics) |
|---|---:|---:|---:|---|---|---|
| qwen3.5-0.8b | 8k | 2 GiB | 11 | Q6_K (65.83; 0.00) | Q6_K (58.12; 0.00; 0.00; 6.05) | Q6_K (73.54; 0.00; 0.00; 1.85) |
| qwen3.5-0.8b | 8k | 4 GiB | 12 | Q6_K (65.83; 0.00) | Q6_K (58.12; 0.00; 0.00; 8.20) | Q6_K (73.54; 0.00; 0.00; 2.30) |
| qwen3.5-0.8b | 32k | 2 GiB | 11 | Q6_K (65.83; 0.00) | Q6_K (58.12; 0.00; 0.00; 6.05) | Q6_K (73.54; 0.00; 0.00; 1.85) |
| qwen3.5-0.8b | 32k | 4 GiB | 12 | Q6_K (65.83; 0.00) | Q6_K (58.12; 0.00; 0.00; 8.20) | Q6_K (73.54; 0.00; 0.00; 2.30) |
| granite-4.0-h-micro | 8k | 2 GiB | 0 | No fit | No fit | No fit |
| granite-4.0-h-micro | 8k | 4 GiB | 3 | Q5_K_M (83.40; 0.00) | Q5_K_M (79.48; 0.00; 0.00; 3.60) | Q5_K_M (87.33; 0.00; 0.00; 2.20) |
| granite-4.0-h-micro | 32k | 2 GiB | 0 | No fit | No fit | No fit |
| granite-4.0-h-micro | 32k | 4 GiB | 2 | Q5_K_M (83.40; 0.00) | Q5_K_M (79.48; 0.00; 0.00; 0.00) | Q5_K_M (87.33; 0.00; 0.00; 0.50) |
| lfm2.5-1.2b-instruct | 8k | 2 GiB | 3 | Q5_K_M (68.80; 0.00) | Q5_K_M (60.51; 0.83; 0.83; 28.50) | Q5_K_M (77.08; 0.00; 0.00; 30.15) |
| lfm2.5-1.2b-instruct | 8k | 4 GiB | 4 | Q5_K_M (68.80; 0.62) | Q5_K_M (60.51; 0.94; 0.94; 26.50) | Q5_K_M (77.08; 0.31; 0.31; 32.90) |
| lfm2.5-1.2b-instruct | 32k | 2 GiB | 2 | Q5_K_M (68.80; 0.00) | Q5_K_M (60.51; 0.00; 0.00; 8.60) | Q5_K_M (77.08; 0.00; 0.00; 15.60) |
| lfm2.5-1.2b-instruct | 32k | 4 GiB | 4 | Q5_K_M (68.80; 0.62) | Q5_K_M (60.51; 0.94; 0.94; 26.50) | Q5_K_M (77.08; 0.31; 0.31; 32.90) |
| granite-4.0-h-1b | 8k | 2 GiB | 2 | Q4_K_M (74.12; 0.09) | Q5_K_M (67.87; 0.00; 1.64; 38.30) | Q4_K_M (82.01; 0.00; 0.00; 22.85) |
| granite-4.0-h-1b | 8k | 4 GiB | 4 | Q8_0 (75.67; 0.00) | Q8_0 (69.64; 0.00; 0.00; 34.95) | Q4_K_M (82.01; 0.00; 0.31; 54.25) |
| granite-4.0-h-1b | 32k | 2 GiB | 2 | Q4_K_M (74.12; 0.09) | Q5_K_M (67.87; 0.00; 1.64; 38.30) | Q4_K_M (82.01; 0.00; 0.00; 22.85) |
| granite-4.0-h-1b | 32k | 4 GiB | 4 | Q8_0 (75.67; 0.00) | Q8_0 (69.64; 0.00; 0.00; 34.95) | Q4_K_M (82.01; 0.00; 0.31; 54.25) |
| minicpm5-1b | 8k | 2 GiB | 3 | Q8_0 (77.15; 0.00) | Q8_0 (74.27; 0.00; 0.00; 14.45) | Q8_0 (80.03; 0.00; 0.00; 24.55) |
| minicpm5-1b | 8k | 4 GiB | 4 | Q8_0 (77.15; 0.49) | Q8_0 (74.27; 0.94; 0.94; 26.85) | Q8_0 (80.03; 0.03; 0.03; 36.15) |
| minicpm5-1b | 32k | 2 GiB | 2 | Q5_K_M (75.32; 0.00) | Q5_K_M (71.62; 0.00; 0.00; 0.00) | Q5_K_M (79.03; 0.00; 0.00; 0.00) |
| minicpm5-1b | 32k | 4 GiB | 4 | Q8_0 (77.15; 0.49) | Q8_0 (74.27; 0.94; 0.94; 26.85) | Q8_0 (80.03; 0.03; 0.03; 36.15) |

| Selected checkpoint | Variant | 8k buffers MiB | 32k buffers MiB | Decode tok/s (SD) | Prefill tok/s (SD) |
|---|---|---:|---:|---:|---:|
| qwen3.5-0.8b | Q6_K | 766.3 | 1078.3 | 217.7 (2.0) | 5366.6 (895.9) |
| granite-4.0-h-micro | Q5_K_M | 2378.5 | 2594.5 | 72.8 (0.3) | 2015.7 (16.0) |
| lfm2.5-1.2b-instruct | Q5_K_M | 970.2 | 1282.2 | 208.5 (1.0) | 5339.0 (1641.9) |
| granite-4.0-h-1b | Q8_0 | 1655.8 | 1871.8 | 95.6 (0.5) | 3356.7 (24.6) |
| granite-4.0-h-1b | Q5_K_M | 1169.1 | 1385.1 | 125.3 (0.4) | 3446.5 (138.7) |
| granite-4.0-h-1b | Q4_K_M | 1028.5 | 1244.5 | 126.3 (0.5) | 3305.7 (172.9) |
| minicpm5-1b | Q8_0 | 1134.0 | 1734.0 | 164.1 (1.3) | 6936.3 (1111.2) |
| minicpm5-1b | Q5_K_M | 856.0 | 1456.0 | 223.2 (1.3) | 6709.0 (1697.1) |

<!-- END GENERATED TABLES -->
