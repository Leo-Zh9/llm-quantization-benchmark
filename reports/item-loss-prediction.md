# Which individual answers are vulnerable?

[Normalized logit divergence](divergence-prediction-exploration.md) did not improve on quantization format alone in the first aggregate experiment. A second question is whether previously correct answers on difficult items are more likely to break under quantization.

Use five serial checkpoints from four families (Gemma, Llama, Ministral and Qwen, with two Qwen sizes), the same 516 items, and Q8_0, Q5_K_M and Q4_K_M. The target is binary: an answer passed at the 16-bit reference and fails at the specified quant. Items that failed at reference are excluded, rather than being counted as retained. This experiment predicts loss conditional on already having a reference result; it is not a substitute for measuring unquantized accuracy.

## Method

For each held-out family:

1. Fit the observed fraction of lost reference passes separately for each suite and quant format on all other families.
2. Estimate item difficulty as one minus the reference pass rate on the same item across other families, averaging each family equally. For training items, exclude both their own family and the held-out family. For held-out items, use only training families.
3. Center difficulty by its training mean within each suite/format group. Fit a single pooled least-squares slope to the binary loss residuals, then clip the predictions to [0, 1].

The baseline and the adjusted predictor use the same labeled training data. The extra feature requires other reference evaluations, but no quantized evaluation of the new checkpoint. It is specific to known benchmark items; it says nothing about predicting entirely unseen prompts.

Compare Brier scores (the mean squared error between predicted probabilities and binary outcomes; lower is better). First average over the eligible items of each checkpoint/quant pair, then average pairs equally. Each family fold excludes all its quantized outcomes from training.

## Results

| Held-out family | Eligible item/quant records | Suite + format | + item difficulty |
|---|---:|---:|---:|
| Gemma | 1,299 | 0.045251 | 0.043923 |
| Llama | 1,128 | 0.080894 | 0.079115 |
| Ministral | 1,176 | 0.059225 | 0.057542 |
| Qwen | 2,571 | 0.063392 | 0.061640 |
| **Equal checkpoint/quant mean** | **6,174** | **0.062431** | **0.060772** |
| Equal family mean | | 0.062190 | 0.060555 |

The difficulty feature reduces the aggregate Brier score by 2.7%, with a positive fitted slope and lower error in all four held-out-family folds. This is a small improvement, not a reliable generalization claim. The same task items are used across checkpoints, three formats reuse each reference outcome, and only four model families contribute independent architecture-level evidence.

The item-pooled results by suite show where the improvement comes from:

| Suite | Eligible records | Suite + format | + item difficulty |
|---|---:|---:|---:|
| Coding | 912 | 0.059074 | 0.056872 |
| Math | 1,539 | 0.052640 | 0.049889 |
| Reasoning | 1,269 | 0.116217 | 0.114384 |
| Long context | 537 | 0.000000 | 0.000036 |
| Tools | 1,074 | 0.010123 | 0.010511 |
| Instructions | 843 | 0.095725 | 0.093827 |

Long context has no observed losses at these shared formats; the pooled slope produces a small false positive loss probability. Tool calling also gets slightly worse. A predictor should not be assumed useful for every capability.

## Reproduce

```sh
python -m qrc.item_risk results gemma-4-e2b-it:gemma llama-3.2-3b-instruct:llama ministral-3-3b-instruct-2512:ministral qwen3.5-2b:qwen qwen3.5-4b-serial:qwen
```

These are development data. Freeze the feature and comparison before testing new independent families. No additional inference or changes to the scorer were needed.

See also the [paired item-bootstrap uncertainty check](item-risk-uncertainty.md) on the six-checkpoint development set, conditional on the existing predictions.
