# Item-level prediction: uncertainty on the development results

The item-difficulty adjustment reduced Brier error from 0.057275 to 0.055969 on the six-checkpoint development set, using the same [leave-one-family-out predictor](item-loss-prediction.md) and three shared quant formats. That is a small gain, and the 7,551 eligible item/quant records are not independent: a question appears in several checkpoints and three quantized variants.

Resample the original items separately within each of the six suites, sharing every sampled item index across checkpoints and quants. Hold the fitted development predictions fixed and average over the eligible reference-pass records in each configuration, then weight configurations equally. Report adjusted minus baseline Brier score (negative is better).

| Group | Eligible records | Brier difference | 95% item-bootstrap interval |
|---|---:|---:|---:|
| Equal configuration mean | 7,551 | -0.001306 | [-0.001831, -0.000806] |
| Coding | 1,143 | -0.001120 | [-0.002260, -0.000071] |
| Math | 1,866 | -0.002042 | [-0.003455, -0.000887] |
| Reasoning | 1,560 | -0.001921 | [-0.003263, -0.000642] |
| Long context | 645 | +0.000033 | [0, +0.000099] |
| Tools | 1,302 | +0.000275 | [+0.000016, +0.000559] |
| Instructions | 1,035 | -0.001661 | [-0.003314, -0.000041] |

Suite rows pool eligible records, rather than weighting configurations equally. These intervals describe sensitivity to the mix of evaluated items, **conditional on the existing models, fitted predictions and fixed suite sizes**. They do not include training-set uncertainty, run-to-run inference variability or the uncertainty of generalizing to a new model family. Four development families still provide only four family-level folds, and the held-out folds overlap in training data. Do not treat these intervals as independent confirmation. The Granite protocol remains unchanged.

## Reproduce

From the repository root with NumPy 2.3.5 available, use the six development checkpoints at commit [4b81752](https://github.com/Leo-Zh9/quantization-benchmark/tree/4b81752e7db7568b922c7c8c936cbf4907ebf0d8) (the predictor code is in current main). 5,000 shared item resamples, seed 20261227.

```python
import numpy as np
from pathlib import Path
from qrc import item_risk as ir
from qrc.predict import SUITES, QUANTS

families = {
    "gemma-4-e2b-it": "gemma", "gemma-4-e4b-it": "gemma",
    "llama-3.2-3b-instruct": "llama",
    "ministral-3-3b-instruct-2512": "ministral",
    "qwen3.5-2b": "qwen", "qwen3.5-4b-serial": "qwen",
}
ref, quant = ir.load(Path("results"), families)
configs = [(m, q) for m in families for q in QUANTS]
items = {s: list(ref[next(iter(families)), s]) for s in SUITES}
keys = [(s, i) for s in SUITES for i in items[s]]
ix = {k: j for j, k in enumerate(keys)}
scores = np.zeros((len(configs), len(keys), 2))
eligible = np.zeros(scores.shape[:2])
for f in sorted(set(families.values())):
    train = [m for m in families if families[m] != f]
    test = [m for m in families if families[m] == f]
    centers, slope = ir.fit(ir.examples(ref, quant, families, train, train))
    for row in ir.examples(ref, quant, families, test, train):
        m, s, q, i, _, y = row
        c, j = configs.index((m, q)), ix[s, i]
        b, a = ir.predict(row, centers, slope)
        scores[c, j] = ((b-y)**2, (a-y)**2)
        eligible[c, j] = 1

rng = np.random.default_rng(20261227)
w = np.concatenate([
    rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=5000)
    for ids in items.values()
], axis=1)
delta = scores[:, :, 1] - scores[:, :, 0]
print((scores.sum(axis=1) / eligible.sum(axis=1)[:, None]).mean(axis=0))
print(np.percentile((w @ delta.T / (w @ eligible.T)).mean(axis=1), [2.5, 97.5]))
for s, ids in items.items():
    j = [ix[s, i] for i in ids]
    d, n = delta[:, j].sum(axis=0), eligible[:, j].sum(axis=0)
    print(s, int(n.sum()), d.sum()/n.sum(),
          np.percentile((w[:, j] @ d)/(w[:, j] @ n), [2.5, 97.5]))
```
