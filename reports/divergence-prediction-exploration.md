# Can logit divergence predict the loss of task accuracy?

The main question is whether cheap measurements of quantization damage can predict which capabilities a model will lose, including for models that have not yet been evaluated. The format alone is a useful baseline: a lower-bit quantization tends to perturb more outputs. An additional metric needs to improve on that baseline.

## Exploratory design

Use four already measured checkpoints (Gemma 4 E2B, Ministral 3B, Llama 3.2 3B, Qwen3.5 4B serial) and their shared Q8_0, Q5_K_M and Q4_K_M formats. All 12 non-reference configurations use the [same pinned serial protocol](comparing-models.md). The historical concurrent Qwen run is excluded.

Two targets, computed from paired item IDs against the model's BF16-derived F16 reference:

- **Lost reference passes:** percentage of previously correct answers that become incorrect. A zero reference-pass count leaves this target undefined for that suite.
- **Net macro delta:** percentage-point difference in accuracy, with equal weight per suite. Newly correct answers offset losses; this target is defined even when the reference passes none.

Hold out all three quants of a checkpoint. Fit the mean outcome per format on the other checkpoints. For each augmented model, normalize its divergence or top-1 disagreement by the respective Q8 measurement using a log ratio, center the feature within format using training checkpoints only, and fit one common least-squares slope to the training residuals. Repeat for each checkpoint. The mean absolute error (MAE) weights each quant/checkpoint pair equally. This is an exploratory procedure, not a held-out confirmation experiment.

## Results

| Target | Format only | + normalized KL | + normalized top-1 disagreement |
|---|---:|---:|---:|
| Lost reference passes (pp) | 2.900 | 7.071 | 5.675 |
| Net macro delta (pp) | 1.146 | 2.065 | 1.860 |

Neither augmented metric improves the aggregate prediction on these four checkpoints. Reasoning is particularly difficult: for lost reference passes, format alone has 10.521 pp MAE; adding KL gives 23.160 pp. Conversely, the narrow needle-retrieval suite has no pass/fail variation at these formats, so every method has zero error there. Neither finding establishes performance on other reasoning or long-context tasks.

The result does not imply that KL or top-1 disagreement cannot be useful within a model. It says that these particular normalizations have not shown incremental predictive value on the current development sample. Q8 anchoring also requires an extra quant run, and the divergence values depend on llama.cpp's encoded reference (see the [Gemma caveat](gemma-4-e2b-it.md)). Four families are too few to estimate generalization reliably.

## Next experiments

Expand same-family sizes first, then independent families. Separate architecture, size and uploader/quantization recipe effects where possible; do not interpret a size series as a causal scaling experiment. Use complete model or family groups for validation, not a random split of quant variants from the same model. Fix the predictor, targets, training groups and held-out families before running the final test. Report error against format-only predictions, task-specific errors, uncertainty, and unsuccessful predictors.

## Reproduce

After auditing the complete serial ladders:

```sh
python -m qrc.predict results gemma-4-e2b-it:gemma ministral-3-3b-instruct-2512:ministral llama-3.2-3b-instruct:llama qwen3.5-4b-serial:qwen
```

The script reads the raw item outcomes and saved divergence metrics, checks cohort fingerprints, and prints both checkpoint- and family-held-out MAE by task. With one checkpoint per family these two splits are identical. A nonpositive log-ratio anchor is rejected rather than replaced by an arbitrary constant. All results here are development data; they are not an independent final test.
