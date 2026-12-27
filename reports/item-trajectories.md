# Do item failures persist as precision drops?

The six audited serial checkpoints have a shared four-format ladder (BF16, Q8_0, Q5_K_M and Q4_K_M). Among their 3,096 model/item pairs, the BF16 reference passes 2,517. A stricter question than average score retention is whether those same items stay correct as the weights are compressed.

## Pass/fail trajectories

Each three-digit pattern below records Q8_0, Q5_K_M and Q4_K_M in that order. Only reference-correct items are included; 1 means correct. A monotone loss has no 0-to-1 transition.

| Checkpoint | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 | Reference passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma E2B | 4 | 2 | 3 | 3 | 4 | 10 | 18 | 389 | 433 |
| Gemma E4B | 3 | 0 | 1 | 4 | 1 | 11 | 9 | 430 | 459 |
| Llama 3B | 6 | 3 | 5 | 4 | 10 | 14 | 35 | 299 | 376 |
| Ministral 3B | 6 | 1 | 5 | 7 | 4 | 12 | 22 | 335 | 392 |
| Qwen 2B | 6 | 4 | 4 | 6 | 19 | 9 | 42 | 292 | 382 |
| Qwen 4B | 2 | 3 | 2 | 3 | 2 | 7 | 10 | 446 | 475 |
| Total | 27 | 13 | 20 | 27 | 40 | 63 | 136 | 2191 | 2517 |

- 2,191/2,517 reference passes survive all three formats (87.0%).
- 326 fail at least once; 123 of these recover at a lower precision (37.7%).
- Only 27 fail in all three formats.

An early failure is associated with later failure, but it misses most Q4 losses. Of 87 Q8 losses, 47 remain incorrect at Q4 (54.0%). Of 2,430 reference passes retained at Q8, 176 fail at Q4 (7.2%). Screening for Q8 losses alone would identify only 47 of the 223 Q4 losses (21.1% recall).

The 579 reference-incorrect pairs are also non-static: 219 pass at least one compressed format, but only 21 pass all three. This does not establish that quantization improves a capability.

## Scope

This is a descriptive analysis of the six development checkpoints, not a new held-out predictor. Counts pool model/item pairs; several models answer the same items, so these are not independent observations. Format recipes differ and the runs do not isolate bit width. One greedy run per variant cannot distinguish persistent effects from run-to-run variation. The independent-family protocol and its predictors remain unchanged.

## Reproduce

Run from the repository root with the six audited serial ladders present. The existing loader checks the quality protocol and item IDs; the historical concurrent Qwen run is excluded.

```python
from collections import Counter
from pathlib import Path
from qrc import item_risk, predict

models = (
    "gemma-4-e2b-it", "gemma-4-e4b-it",
    "llama-3.2-3b-instruct", "ministral-3-3b-instruct-2512",
    "qwen3.5-2b", "qwen3.5-4b-serial",
)
ref, quant = item_risk.load(Path("results"), models)
for model in models:
    counts = {True: Counter(), False: Counter()}
    for suite in predict.SUITES:
        for item, passed in ref[model, suite].items():
            pattern = "".join(str(int(quant[model, suite, q][item]))
                              for q in predict.QUANTS)
            counts[passed][pattern] += 1
    print(model, counts)
```

Data: [six-checkpoint corpus](https://github.com/Leo-Zh9/quantization-benchmark/tree/4b81752e7db7568b922c7c8c936cbf4907ebf0d8/results).
