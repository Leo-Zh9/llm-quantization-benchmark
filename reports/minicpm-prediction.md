# MiniCPM5: a third test of the frozen predictors

The [independent-family protocol](independent-family-test.md) froze the training set and predictive methods before Granite Micro was evaluated. This is a retrospective application to the newly available [MiniCPM5 1B ladder](minicpm5-1b.md), not a prospectively registered choice of checkpoint. The six original serial checkpoints remain the entire training set; Qwen 0.8B, both Granites, Liquid and MiniCPM are excluded from fitting. No parameter, threshold, target, weighting or task was changed after seeing MiniCPM.

## Aggregate prediction

Lower mean absolute error (MAE) is better. Each cell summarizes three predictions (Q8_0, Q5_K_M and Q4_K_M) on the named checkpoint. Loss is the percentage of reference-correct items that become incorrect; delta is the six-suite equal-weight macro accuracy change in percentage points.

| Checkpoint | Target | Format only MAE pp | + normalized KL | + normalized disagreement |
|---|---|---:|---:|---:|
| Granite 3B | Lost passes (%) | 1.110 | 1.077 | 1.749 |
| Granite 3B | Macro delta (pp) | 1.042 | 1.040 | 1.047 |
| Liquid 1.2B | Lost passes (%) | 2.897 | 2.765 | 4.442 |
| Liquid 1.2B | Macro delta (pp) | 0.293 | 0.235 | 0.598 |
| MiniCPM 1B | Lost passes (%) | 7.283 | 7.130 | 8.271 |
| MiniCPM 1B | Macro delta (pp) | 4.120 | 4.052 | 4.315 |

Normalized KL improves both aggregate MAEs by small amounts on all three checkpoints; disagreement worsens both on all three. For MiniCPM, however, absolute errors are substantially larger than for Granite or Liquid. The predicted Q4 loss is 9.59% with KL versus 25.13% observed; predicted macro change is −2.54 pp versus −12.99 pp observed. The largest errors include reasoning: Q4 loses 48.28% of reference passes and 30 pp of reasoning accuracy. The format and KL models miss this collapse. Even the direction of the KL-adjusted Q5 reasoning delta is wrong. The reference Q8 normalization does not identify the severe low-bit degradation here.

These results strengthen the evidence that normalized KL has a modest incremental signal, but they weaken the case that it is a useful stand-alone quantitative predictor. This is one additional checkpoint and one community conversion, not a controlled architecture intervention. Absolute KL is never compared across different tokenizers.

## Every MiniCPM prediction

Each row gives observed target and all three frozen predictions in percentage points (loss expressed as percent of reference passes). Rounded to three decimals; full precision is available from the reproducer.

| Target | Suite | Quant | Observed | Format | KL | Disagreement |
|---|---|---|---:|---:|---:|---:|
| loss | all | Q8_0 | 4.922 | 3.582 | 3.582 | 3.582 |
| loss | all | Q5_K_M | 10.622 | 5.904 | 6.113 | 4.640 |
| loss | all | Q4_K_M | 25.130 | 9.339 | 9.589 | 7.637 |
| delta | all | Q8_0 | -0.486 | -0.451 | -0.451 | -0.451 |
| delta | all | Q5_K_M | -2.315 | -0.544 | -0.637 | -0.295 |
| delta | all | Q4_K_M | -12.986 | -2.431 | -2.542 | -2.095 |
| loss | coding | Q8_0 | 1.667 | 3.415 | 3.415 | 3.415 |
| loss | coding | Q5_K_M | 10.000 | 5.689 | 5.544 | 5.113 |
| loss | coding | Q4_K_M | 28.333 | 9.137 | 8.964 | 8.362 |
| delta | coding | Q8_0 | 0.000 | -1.667 | -1.667 | -1.667 |
| delta | coding | Q5_K_M | -3.750 | -2.083 | -3.604 | -2.779 |
| delta | coding | Q4_K_M | -17.500 | -3.333 | -5.153 | -4.270 |
| loss | math | Q8_0 | 5.882 | 3.095 | 3.095 | 3.095 |
| loss | math | Q5_K_M | 14.118 | 4.158 | 3.395 | 2.544 |
| loss | math | Q4_K_M | 28.235 | 7.980 | 7.066 | 5.807 |
| delta | math | Q8_0 | 0.833 | -0.139 | -0.139 | -0.139 |
| delta | math | Q5_K_M | -1.667 | -0.694 | -0.447 | -0.429 |
| delta | math | Q4_K_M | -13.333 | -3.194 | -2.898 | -2.837 |
| loss | reasoning | Q8_0 | 10.345 | 6.667 | 6.667 | 6.667 |
| loss | reasoning | Q5_K_M | 19.540 | 13.893 | 16.569 | 11.129 |
| loss | reasoning | Q4_K_M | 48.276 | 19.015 | 22.218 | 15.293 |
| delta | reasoning | Q8_0 | -5.000 | 0.139 | 0.139 | 0.139 |
| delta | reasoning | Q5_K_M | -9.167 | -1.111 | 0.836 | 1.191 |
| delta | reasoning | Q4_K_M | -30.000 | -3.472 | -1.142 | -0.373 |
| loss | longctx | Q8_0 | 0.000 | 0.000 | 0.000 | 0.000 |
| loss | longctx | Q5_K_M | 5.556 | 0.000 | 0.000 | 0.000 |
| loss | longctx | Q4_K_M | 8.333 | 0.000 | 0.000 | 0.000 |
| delta | longctx | Q8_0 | 0.000 | 0.000 | 0.000 | 0.000 |
| delta | longctx | Q5_K_M | -5.556 | 0.000 | 0.000 | 0.000 |
| delta | longctx | Q4_K_M | -8.333 | 0.000 | 0.000 | 0.000 |
| loss | tools | Q8_0 | 1.449 | 0.000 | 0.000 | 0.000 |
| loss | tools | Q5_K_M | 4.348 | 0.219 | 0.626 | 0.430 |
| loss | tools | Q4_K_M | 10.145 | 3.150 | 3.636 | 3.433 |
| delta | tools | Q8_0 | -1.250 | 0.000 | 0.000 | 0.000 |
| delta | tools | Q5_K_M | -2.500 | 1.458 | 0.235 | 0.383 |
| delta | tools | Q4_K_M | -7.500 | -1.667 | -3.131 | -3.115 |
| loss | instruct | Q8_0 | 6.122 | 7.789 | 7.789 | 7.789 |
| loss | instruct | Q5_K_M | 2.041 | 9.549 | 9.827 | 6.957 |
| loss | instruct | Q4_K_M | 8.163 | 13.768 | 14.101 | 10.278 |
| delta | instruct | Q8_0 | 2.500 | -1.042 | -1.042 | -1.042 |
| delta | instruct | Q5_K_M | 8.750 | -0.833 | -0.840 | -0.133 |
| delta | instruct | Q4_K_M | -1.250 | -2.917 | -2.925 | -1.974 |

### MAE by suite and target

| Target | Suite | Format | KL | Disagreement |
|---|---|---:|---:|---:|
| loss | all | 7.283 | 7.130 | 8.271 |
| delta | all | 4.120 | 4.052 | 4.315 |
| loss | coding | 8.419 | 8.525 | 8.869 |
| delta | coding | 5.833 | 4.720 | 5.289 |
| loss | math | 11.001 | 11.560 | 12.263 |
| delta | math | 4.028 | 4.209 | 4.235 |
| loss | reasoning | 12.862 | 10.902 | 15.024 |
| delta | reasoning | 13.241 | 14.666 | 15.041 |
| loss | longctx | 4.630 | 4.630 | 4.630 |
| delta | longctx | 4.630 | 4.630 | 4.630 |
| loss | tools | 4.191 | 3.893 | 4.026 |
| delta | tools | 3.681 | 2.785 | 2.839 |
| loss | instruct | 4.926 | 5.130 | 2.899 |
| delta | instruct | 4.931 | 4.936 | 4.383 |

## Individual-item loss prediction

The unchanged item-consensus model estimates loss only among reference-correct items. Lower Brier score is better. It is fitted on the six training checkpoints, with reference consensus built from training families only. MiniCPM provides 1,158 item/quant evaluations (386 reference passes × three quants), not 1,158 independent models.

| Checkpoint | Format baseline | + reference consensus | Relative reduction |
|---|---:|---:|---:|
| Granite 3B | 0.047894 | 0.045746 | 4.48% |
| Liquid 1.2B | 0.081145 | 0.079377 | 2.18% |
| MiniCPM 1B | 0.115744 | 0.113675 | 1.79% |

The direction of the overall improvement agrees with Granite and Liquid, but MiniCPM has only a 1.79% relative reduction and high absolute error. The adjustment is not uniformly beneficial: retrieval and tools worsen, and the Q4 item-loss Brier score remains about 0.20.

| MiniCPM suite | n | Format Brier | Consensus Brier |
|---|---:|---:|---:|
| coding | 180 | 0.117442 | 0.114216 |
| math | 255 | 0.144333 | 0.139123 |
| reasoning | 261 | 0.201707 | 0.200339 |
| longctx | 108 | 0.046296 | 0.046335 |
| tools | 207 | 0.051348 | 0.051818 |
| instruct | 147 | 0.053145 | 0.051577 |

| MiniCPM quant | n | Format Brier | Consensus Brier |
|---|---:|---:|---:|
| Q8_0 | 386 | 0.046195 | 0.045562 |
| Q5_K_M | 386 | 0.095895 | 0.092992 |
| Q4_K_M | 386 | 0.205141 | 0.202472 |

## Reproduction and limits

Run from the repository root:

```sh
python -m qrc.minicpm_holdout
```

The script invokes the existing public score validator, verifies the frozen input/scorer and GPU/build hashes against the serial training results, and reuses the exact existing aggregate and item-level predictors. It prints full-precision predictions and errors for all three held-out checkpoints, plus Brier scores by suite and quant. It requires no private archive or generated content from the held-out checkpoints.

There are just three named formats per checkpoint, and the same frozen items are reused. Relative error reductions are descriptive, not significance tests across independent models. MiniCPM was chosen retrospectively from available audited data. Calibration provenance is unverified and architecture, model size and training vary. The previous model-family results and fixed protocol remain unchanged.
