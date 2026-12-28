# How stable are the recommended quants?

The README recommends the smallest GGUF whose overall retention is within one point of the highest-scoring configuration that fits a memory budget. How often would that rule choose the same file if the mix of evaluation items changed?

This analysis uses the six audited serial checkpoints: 40 model/precision combinations and 20,640 item outcomes. The historical concurrent Qwen ladder and the pending Qwen 0.8B, Granite and LiquidAI results are excluded.

## Method

Draw 10,000 stratified bootstrap samples with replacement, retaining the original number of items in each suite (80 coding, 120 math, 120 reasoning, 36 long context, 80 tools and 80 instruction following). Each draw uses the same sampled item indices for all quants and their 16-bit reference, preserving paired outcomes.

For each draw, compute the pass rate of each quant in each suite, divide by the corresponding resampled reference pass rate and average the six ratios equally, multiplied by 100. This is the existing retention metric, not absolute macro accuracy. Keep configurations whose recorded Tesla T4 CUDA buffer totals at 8k context plus 512 MiB fit the budget. Memory measurements and file sizes are fixed. Then select the smallest file within one retention point of the best fitting configuration.

- **Reselected:** fraction of draws choosing the original recommendation.
- **Within one point:** fraction of draws where the original recommendation is within one retention point of the best fitting alternative, even if a smaller file is selected.
- **95th-percentile regret:** 95th percentile of the gap between the best fitting configuration and the original recommendation, in retention points.

The last two help distinguish selection changes driven by file size from larger quality differences.

## Results

| Model | Budget | Original pick | Reselected | Within one point | 95th-percentile regret |
|---|---:|---|---:|---:|---:|
| Gemma E2B | 6 GiB | Q5_K_M | 59.07% | 70.99% | 2.49 |
| Gemma E2B | 8 GiB | Q5_K_M | 59.07% | 70.99% | 2.49 |
| Gemma E2B | 12 GiB | Q5_K_M | 59.07% | 70.99% | 2.49 |
| Gemma E4B | 6 GiB | Q4_K_M | 66.33% | 66.33% | 2.15 |
| Gemma E4B | 8 GiB | Q4_K_M | 66.33% | 66.33% | 2.15 |
| Gemma E4B | 12 GiB | Q4_K_M | 44.54% | 44.54% | 2.58 |
| Llama 3B | 6 GiB | Q8_0 | 67.42% | 93.27% | 1.30 |
| Llama 3B | 8 GiB | BF16 | 62.61% | 95.46% | 0.92 |
| Llama 3B | 12 GiB | BF16 | 62.61% | 95.46% | 0.92 |
| Ministral 3B | 6 GiB | Q5_K_M | 71.68% | 86.22% | 2.04 |
| Ministral 3B | 8 GiB | Q5_K_M | 64.65% | 74.90% | 2.71 |
| Ministral 3B | 12 GiB | Q5_K_M | 64.65% | 74.90% | 2.71 |
| Qwen 2B | 6 GiB | Q8_0 | 21.83% | 41.91% | 3.62 |
| Qwen 2B | 8 GiB | Q8_0 | 21.83% | 41.91% | 3.62 |
| Qwen 2B | 12 GiB | Q8_0 | 21.83% | 41.91% | 3.62 |
| Qwen 4B (serial) | 6 GiB | Q4_K_M | 42.54% | 45.43% | 2.92 |
| Qwen 4B (serial) | 8 GiB | Q4_K_M | 42.54% | 45.43% | 2.92 |
| Qwen 4B (serial) | 12 GiB | Q4_K_M | 38.63% | 40.71% | 2.98 |

The 16 and 24 GiB results equal those at 12 GiB because the same configurations fit. The budgets use binary GiB, consistent with the report generator's MiB-to-budget conversion.

At 6 GiB, Qwen 2B's original Q8_0 recommendation recurs in 21.83% of draws, compared with Q5_K_M (30.91%) and BF16 (25.37%). Qwen 4B Q4_K_M recurs in 42.54%, followed by Q5_K_M (28.08%) and Q6_K (17.62%). The recommendations remain useful starting points, but the differences among these files do not establish a decisive winner.

Llama 3B's Q8_0 at 6 GiB is selected in 67.42% of draws but remains within one point of the best fitting configuration in 93.27%. A change in the exact recommendation need not imply a large quality penalty.

More memory need not make a recommendation more stable: Gemma E4B's Q4_K_M recommendation remains the same across budgets, but BF16 becomes eligible at 12 GiB; the original pick is then reselected in 44.54% of draws rather than 66.33%.

## Limits

These results describe sensitivity to the mixture of existing items, not the probability that a quant is best in production. The configurations were evaluated on fixed prompts, with one GPU type and a pinned llama.cpp build. Resampling does not measure new prompt distributions, repeat-run variance, or uncertainty across unseen model families. Related tasks may also be correlated in ways this suite-stratified item bootstrap does not capture.

Measured CUDA buffers are not total process or system memory and do not establish fit on another GPU. This does not change the recommendation rule, task scores, or frozen independent-family test.

## Reproduce

Run from the repository root with NumPy 2.3.5 (seed 20261228), after validating the six model ladders with `python -m qrc audit <model> --full-offload`. The script uses exact raw item counts for the point estimates and checks that the selected file also matches the rounded task scores used by the report generator.

```python
from pathlib import Path
from collections import Counter
import json
import numpy as np
from qrc.predict import outcomes, SUITES

models = ['gemma-4-e2b-it','gemma-4-e4b-it','llama-3.2-3b-instruct','ministral-3-3b-instruct-2512','qwen3.5-2b','qwen3.5-4b-serial']
rng = np.random.default_rng(20261228)
draws = 10000
counts = dict(zip(SUITES, [80,120,120,36,80,80]))
idx = {s:rng.integers(n, size=(draws,n)) for s,n in counts.items()}
for model in models:
    p = Path('results') / model
    rows = [json.loads(x.read_text()) for x in sorted((p/'quality').glob('*.json'))]
    quants = [x['quant'] for x in rows]
    base = quants.index('BF16')
    samples, exact, rounded = [], [], []
    for suite in SUITES:
        ref = outcomes(p/'quality/items/BF16'/f'{suite}.jsonl')
        obs = [outcomes(p/'quality/items'/q/f'{suite}.jsonl') for q in quants]
        assert len(ref) == counts[suite] and all(o.keys()==ref.keys() for o in obs)
        a = np.array([[o[k] for k in sorted(ref)] for o in obs])
        exact.append(a.mean(axis=1))
        rounded.append([r['tasks'][suite]['score'] for r in rows])
        samples.append(a[:,idx[suite]].mean(axis=2))
    arr = np.array(samples)
    assert np.all(arr[:,base,:]>0)
    ret = (100*arr/arr[:,base:base+1,:]).mean(axis=0)
    point, published = np.array(exact), np.array(rounded)
    point = (100*point/point[:,base:base+1]).mean(axis=0)
    published = (100*published/published[:,base:base+1]).mean(axis=0)
    size = np.array([r['size_gb'] for r in rows])
    vram = []
    for q in quants:
        v = json.loads((p/'speed/tesla-t4'/f'{q}.json').read_text())['vram']['8192']
        vram.append(v['total_mib'] if v['fits'] else np.inf)
    vram = np.array(vram)
    for budget in [6,8,12,16,24]:
        fits = np.flatnonzero(vram+512<=budget*1024)
        fits = fits[np.argsort(size[fits],kind='stable')]
        pick = fits[np.flatnonzero(point[fits]>=point[fits].max()-1)[0]]
        assert pick == fits[np.flatnonzero(published[fits]>=published[fits].max()-1)[0]]
        best = ret[fits].max(axis=0)
        choice = fits[(ret[fits]>=best-1).argmax(axis=0)]
        regret = best-ret[pick]
        print(f'{model}|{budget}|{quants[pick]}|{100*(choice==pick).mean():.2f}|{100*(regret<=1).mean():.2f}|{np.quantile(regret,.95):.2f}|{",".join(quants[i] for i in fits)}|{dict(Counter(quants[i] for i in choice))}')
```

All six full-offload audits passed on the source snapshot, covering 40 variants and 20,640 outcomes on Tesla T4, llama.cpp b13350 (557d16642). The six ladders and evaluation code are unchanged between commit `7bf8c825379faa9e03225d3895ad2d5b78bd6add` and the report's parent. Exact-count and rounded-score picks agreed for every model and budget. Independent calculation from per-draw integer item multiplicities and matrix multiplication reproduced the displayed statistics.
