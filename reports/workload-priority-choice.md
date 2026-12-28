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
