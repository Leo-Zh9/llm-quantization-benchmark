# What predicts capability loss so far

None of the predictors defined in this project is accurate enough to replace running the tasks. Normalized KL did worse than quantization format alone on the development checkpoints and only slightly better in aggregate on the three later checkpoints, where it still missed most of the MiniCPM5 Q4 collapse. Item difficulty gives a small gain for questions that are already in the benchmark, when the target checkpoint's own reference result on that question is known.

This page summarizes existing reports and committed results. It adds no predictor, fit or model selection. The reasoning and instruction errors below are printed by the first command under Reproduce.

## Terms

- **Lost reference passes:** percentage of items the 16-bit reference answered correctly that the quant gets wrong.
- **Macro delta:** change in accuracy in percentage points (pp), with the six suites weighted equally.
- **MAE / Brier:** error of the prediction; lower is better.
- **Prospective:** predictor, training set and comparison were fixed in a commit before the tested checkpoint's outcomes existed. This is a within-project freeze, not an external registration.
- **Retrospective:** fitted on, or applied after, outcomes that were already available.

All aggregate and item-level tests cover only Q8_0, Q5_K_M and Q4_K_M.

| Predictor | What it uses | Defined in |
|---|---|---|
| Format alone (baseline) | Mean outcome of that format on training checkpoints | [divergence study](divergence-prediction-exploration.md) |
| Normalized KL | Baseline plus log ratio of mean KL to the checkpoint's Q8_0 | same |
| Normalized top-1 disagreement | Baseline plus the same ratio for top-1 disagreement | same |
| Item difficulty | Suite/format loss rate plus how often other families' references miss the item | [item loss](item-loss-prediction.md) |
| Tail excess | Growth of p99 KL beyond growth of mean KL, relative to Q8_0 | [tail-excess protocol](tail-excess-protocol.md) |

## Aggregate prediction (MAE, pp)

| Evaluation | Status | Target | Format | KL | Top-1 | Tail excess |
|---|---|---|---:|---:|---:|---:|
| 4 development checkpoints | Retrospective | Lost passes | 2.900 | 7.071 | 5.675 | |
| | | Macro delta | 1.146 | 2.065 | 1.860 | |
| 6 development checkpoints | Retrospective | Lost passes | 3.436 | 5.669 | | 6.011 |
| | | Macro delta | 1.189 | 1.502 | | 1.764 |
| Granite 4.0 H Micro | Prospective | Lost passes | 1.110 | 1.077 | 1.749 | |
| | | Macro delta | 1.042 | 1.040 | 1.047 | |
| LFM2.5 1.2B | Frozen predictors; checkpoint not named in the protocol | Lost passes | 2.897 | 2.765 | 4.442 | |
| | | Macro delta | 0.293 | 0.235 | 0.598 | |
| MiniCPM5 1B | Retrospective | Lost passes | 7.283 | 7.130 | 8.271 | |
| | | Macro delta | 4.120 | 4.052 | 4.315 | |

The [frozen protocol](independent-family-test.md) (commit `7ab6a6e`) names Granite. The LFM2.5 configuration was added later the same day (commit `7bf8c82`) and was tested with the same training set and predictors. The [MiniCPM5 report](minicpm-prediction.md) calls its own test a retrospective application. Each held-out cell averages only three predictions. The KL improvements are 0.002 to 0.153 pp and were not tested for significance across models.

## Item-level prediction (Brier score)

| Evaluation | Status | Suite + format | + item difficulty |
|---|---|---:|---:|
| 5 development checkpoints | Retrospective | 0.062431 | 0.060772 |
| 6 development checkpoints | Retrospective | 0.057275 | 0.055969 |
| Granite 4.0 H Micro | Prospective | 0.047894 | 0.045746 |
| LFM2.5 1.2B | Frozen predictors; checkpoint not named in the protocol | 0.081145 | 0.079377 |
| MiniCPM5 1B | Retrospective | 0.115744 | 0.113675 |

On the six development checkpoints the [item bootstrap](item-risk-uncertainty.md) gives a difference of -0.001306, 95% interval [-0.001831, -0.000806]. That interval covers item sampling only, not new model families. Lost passes are defined only for items the target's reference passed, so using the item-difficulty predictor means running that reference first. It also needs other models' results on the same item, so it says nothing about unseen prompts.

## Where they fail

- **Severe low-bit collapse.** MiniCPM5 Q4_K_M lost 25.13% of reference passes (macro delta -12.99 pp). Format alone predicted 9.34% (-2.43), KL 9.59% (-2.54), top-1 disagreement 7.64% (-2.10). On reasoning it lost 48.28% against 22.22% predicted by KL. The KL prediction for Q5_K_M reasoning delta also had the wrong sign (+0.84 against -9.17 observed).
- **Reasoning and instruction following.** On the four development checkpoints, lost-pass MAE for reasoning rose from 10.521 (format) to 23.160 (KL) and 19.940 (top-1); for instructions it rose from 7.079 to 18.306 and 11.314.
- **Long context.** The development data has no losses at these formats, so the aggregate predictors forecast none. MiniCPM5 then lost 5.56% at Q5_K_M and 8.33% at Q4_K_M.
- **Item difficulty is not uniformly helpful.** It was worse than its baseline on long context and tools in development, on tools and long context for Granite, on reasoning and long context for LFM2.5, and on long context and tools for MiniCPM5. MiniCPM5's Q4_K_M item Brier score stayed near 0.20.
- **Format alone hides model differences.** The same Q4_K_M name gave a -0.49 pp change on Qwen3.5 4B and -12.99 pp on MiniCPM5.
- **Scope of KL and top-1.** Both depend on each model's tokenizer and llama.cpp's encoded reference, so absolute values are not thresholds across models. The normalized form also needs a measured Q8_0.

## Related descriptive results

These are retrospective and were not tested as held-out predictors.

- **Early failures.** Of 87 Q8_0 losses, 47 still failed at Q4_K_M, which is 47 of 223 Q4_K_M losses (21.1% recall). See [item trajectories](item-trajectories.md).
- **Model size.** Qwen's Q4_K_M macro delta was -8.75, -6.60 and -0.49 pp at 0.8B, 2B and 4B. Granite's point estimates run the other way (-1.00 pp at 1B and -4.38 pp at 3B), but the interval for that difference, [0.00, 6.92], touches zero, and the Qwen 0.8B to 2B difference is itself uncertain ([-7.01, 2.78]). See [size across families](size-across-families.md).

## Untested

- **The tail-excess test.** It is preregistered on the full six suites and has not run. It needs lower aggregate MAE than both format alone and KL, on both targets, in each of at least two untouched families. Its development errors above are worse than both. EXAONE 4.0 1.2B, the first candidate in the protocol, has only [five-suite results](exaone4-1.2b-noncoding.md) without coding or KL, which do not count as this test.
- Any predictor on formats below Q4_K_M for a held-out family.
- Unseen prompts or tasks, other GPUs, llama.cpp builds or quantization recipes, and run-to-run variation (each variant was run once, greedy).
- Any predictor on the [five-suite results](../noncoding-scores/README.md), which exclude coding and are kept separate from the results above.
- Whether calibration changes these predictions. The [controlled Qwen3.5-2B study](qwen3.5-2b-controlled-noncoding.md) compared matched layouts with and without calibration on five suites, but tested no predictor.

## Reproduce

Run from the repository root. The commands read committed results and print their output; they run no model.

```sh
# 4 development checkpoints (format, KL, top-1)
python -m qrc.predict results gemma-4-e2b-it:gemma ministral-3-3b-instruct-2512:ministral llama-3.2-3b-instruct:llama qwen3.5-4b-serial:qwen

# 6 development checkpoints (format, KL, tail excess)
python -m qrc.tail_excess

# Granite, LFM2.5 and MiniCPM5 (aggregate and item-level)
python -m qrc.minicpm_holdout

# Item difficulty, 5 development checkpoints
python -m qrc.item_risk results gemma-4-e2b-it:gemma llama-3.2-3b-instruct:llama ministral-3-3b-instruct-2512:ministral qwen3.5-2b:qwen qwen3.5-4b-serial:qwen

# Item difficulty, 6 development checkpoints
python -m qrc.item_risk results gemma-4-e2b-it:gemma gemma-4-e4b-it:gemma llama-3.2-3b-instruct:llama ministral-3-3b-instruct-2512:ministral qwen3.5-2b:qwen qwen3.5-4b-serial:qwen

# Size comparisons
python -m qrc.size_evidence
```

The bootstrap interval and the early-failure counts come from the code blocks in [item-risk uncertainty](item-risk-uncertainty.md) (needs NumPy) and [item trajectories](item-trajectories.md).
