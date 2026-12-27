# Independent-family evaluation protocol

Frozen on 2026-12-27, before seeing any Granite 4.0 H Micro benchmark outcomes. The [compatibility preflight](https://www.kaggle.com/code/leozh9/quantization-benchmark-llama-smoke?scriptVersionId=388931175) was queued. This is a fixed within-project test plan, not an externally registered study.

## Data

Train only on the six completed serial checkpoints at commit [4b81752](https://github.com/Leo-Zh9/quantization-benchmark/tree/4b81752e7db7568b922c7c8c936cbf4907ebf0d8):

- Gemma 4 E2B IT and E4B IT
- Llama 3.2 3B Instruct
- Ministral 3 3B Instruct
- Qwen3.5 2B and 4B (serial)

The test family is IBM Granite, starting with the pinned [Granite 4.0 H Micro](../models/granite-4.0-h-micro.yaml) checkpoint. Use BF16-derived F16 as the reference and the three shared quant formats (Q8_0, Q5_K_M, Q4_K_M). Keep the 516-item frozen task protocol and T4/llama.cpp b13350 environment. Qwen 0.8B is not part of this frozen training set even if its run finishes before Granite. Exclude historical concurrent Qwen results.

If a native tool API or full-offload compatibility check fails, report the exclusion rather than assigning a failed benchmark score to an infrastructure incompatibility. Preserve prompts and scorers in any compatibility retry. Do not select a checkpoint based on the eventual scored results.

## Fixed comparisons

1. Aggregate lost reference passes and net macro accuracy delta: a format-only mean versus the same two one-feature residual regressions in [the exploratory divergence study](divergence-prediction-exploration.md). Report all individual predictions and MAE in percentage points for each target and suite. Loss is undefined where there are no reference passes.
2. Probability of individual reference-pass loss: the suite/format probability baseline versus the [item difficulty predictor](item-loss-prediction.md). Estimate item difficulty exclusively from training-family reference evaluations, with each family receiving equal weight. Report mean Brier score equally weighting checkpoint/quant pairs, and item-pooled scores by suite. Do not use held-out quantized outcomes to train the slope.

The primary question is incremental predictive value over the corresponding baseline. Lower error is better; a tie or higher error is a negative result. This first independent family provides a single architecture-level test, not enough evidence for a universal prediction rule. Follow with further independent families using this same training set and predictors before changing the design. Record results and exclusions, including test failures. Do not average a failed compatibility run into an accuracy estimate.

## Reproduction

When the complete Granite ladder passes the full-offload audit:

```sh
python -m qrc.holdout results \
  --training gemma-4-e2b-it:gemma gemma-4-e4b-it:gemma \
    llama-3.2-3b-instruct:llama ministral-3-3b-instruct-2512:ministral \
    qwen3.5-2b:qwen qwen3.5-4b-serial:qwen \
  --holdout granite-4.0-h-micro:granite
```

The script rejects overlapping model/family groups, verifies shared protocol fingerprints, and fits only on the explicit training set. It prints the individual aggregate predictions and observed targets, plus item-level test error by configuration and suite. A development-only smoke test withholding Llama reproduces the existing leave-one-family-out item score; this is not a new final test.
