# When faster token generation is slower overall

The speed table measures generation of 128 tokens with `llama-bench`. A quant can decode each token faster yet spend longer on a task if the model generates more tokens. This is visible at very low precision in both Qwen checkpoints.

## Qwen generation and task time

Each row processes the same 516 items as its 16-bit reference, with the same task-specific output limits. Completion tokens are summed from the saved response metadata. Suite time sums the six recorded task durations in seconds, including request and scoring overhead but excluding model downloads, loading and speed tests.

| Checkpoint | Quant | Completion tokens | Length stops /516 | tok/s | Suite seconds |
|---|---|---:|---:|---:|---:|
| Qwen 2B | BF16 | 122,715 | 25 | 60.4 | 889 |
| Qwen 2B | Q4_K_M | 123,336 | 29 | 98.7 | 692 |
| Qwen 2B | UD-IQ2_M | 223,025 | 162 | 112.2 | 1,159 |
| Qwen 2B | UD-IQ2_XXS | 360,166 | 389 | 111.2 | 1,633 |
| Qwen 4B | BF16 | 106,742 | 7 | 28.3 | 1,617 |
| Qwen 4B | Q4_K_M | 108,051 | 6 | 60.0 | 1,202 |
| Qwen 4B | UD-IQ2_M | 137,164 | 36 | 52.8 | 1,566 |
| Qwen 4B | UD-IQ2_XXS | 325,848 | 321 | 57.8 | 2,860 |

The smallest tested quant generates 2.93x and 3.05x as many tokens as the respective 2B and 4B references. Summed task time rises by 84% and 77%, respectively, despite higher synthetic generation throughput. Q4_K_M has little change in output length and shorter task time in these runs.

## Previously correct items

Count an item as a new length-stop loss only if the reference passed without a length stop and the quant failed with `finish=length`. This is an observed association, not a test of whether extra tokens would recover the answer.

| Checkpoint | Quant | All lost reference passes | New length-stop losses |
|---|---|---:|---:|
| Gemma E2B | Q4_K_M | 29 | 11 |
| Gemma E4B | Q4_K_M | 14 | 2 |
| Llama 3B | Q4_K_M | 56 | 3 |
| Ministral 3B | Q4_K_M | 37 | 1 |
| Qwen 2B | Q4_K_M | 71 | 12 |
| Qwen 4B | Q4_K_M | 16 | 1 |
| Qwen 2B | UD-IQ2_M | 224 | 89 |
| Qwen 2B | UD-IQ2_XXS | 333 | 248 |
| Qwen 4B | UD-IQ2_M | 90 | 22 |
| Qwen 4B | UD-IQ2_XXS | 316 | 235 |

About three quarters of the losses at UD-IQ2_XXS in each Qwen checkpoint end with a new length stop. At Q4_K_M the six models lose 223 previously correct responses, of which 30 end with a new length stop. A fixed token budget is part of the measured capability: removing or increasing it would define a different experiment.

The results are paired by benchmark item and use audited serial runs on T4. Suite times are single measurements with concurrent requests in some suites, not per-request latency or repeatability estimates. The figures do not establish that output length caused the accuracy drop, or that every low-bit recipe behaves this way. A later controlled experiment could repeat a fixed subset with a second output budget, without replacing the original results.

## Reproduce

Run from the repository root against the six serial ladders present at commit `7bf8c825379faa9e03225d3895ad2d5b78bd6add`. No inference or rescoring is involved.

```python
import json
from pathlib import Path

models = [
    "gemma-4-e2b-it", "gemma-4-e4b-it", "llama-3.2-3b-instruct",
    "ministral-3-3b-instruct-2512", "qwen3.5-2b", "qwen3.5-4b-serial",
]

def items(root, quant):
    rows = {}
    for f in (root / "items" / quant).glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            k = f.stem, r["id"]
            assert k not in rows
            assert type(r["ok"]) is bool and not r.get("error")
            rows[k] = r
    assert len(rows) == 516
    return rows

def length_stops(rows):
    return sum(r["finish"] == "length" for r in rows.values())

for model in models:
    base = Path("results") / model
    root = base / "quality"
    ref = items(root, "BF16")
    quantizations = ["BF16", "Q4_K_M"]
    if model.startswith("qwen"):
        quantizations += ["UD-IQ2_M", "UD-IQ2_XXS"]
    for q in quantizations:
        rows = items(root, q)
        assert rows.keys() == ref.keys()
        lost = [k for k in rows if ref[k]["ok"] and not rows[k]["ok"]]
        new_length = sum(ref[k]["finish"] != "length" and
                         rows[k]["finish"] == "length" for k in lost)
        quality = json.loads((root / f"{q}.json").read_text())
        speed = json.loads((base / "speed" / "tesla-t4" / f"{q}.json").read_text())
        print(model, q, sum(r["completion_tokens"] for r in rows.values()),
              length_stops(rows), len(lost), new_length, speed["bench"]["tg128"],
              sum(v["seconds"] for v in quality["tasks"].values()))
```
