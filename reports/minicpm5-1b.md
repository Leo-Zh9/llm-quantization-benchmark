# MiniCPM5 1B

This four-variant community GGUF ladder uses the pinned [model configuration](../models/minicpm5-1b.yaml) and the frozen 516-item serial benchmark. The BF16 source reference is converted to F16 for T4. The [score-only release](../scores/README.md) records 2,064 audited outcomes and aggregate measurements, not generated responses.

## Accuracy

Counts below are correct outcomes. Macro accuracy weights each of the six suites equally; retention divides macro accuracy by the reference macro accuracy. Lost and recovered count paired item flips, not changes in overall capability independent of the benchmark.

| Quant | Coding /80 | Math /120 | Reasoning /120 | Long context /36 | Tools /80 | Instruction /80 | Macro | Retention | Lost / recovered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 60 | 85 | 87 | 36 | 69 | 49 | 77.64% | 100% | 0 / 0 |
| Q8_0 | 60 | 86 | 81 | 36 | 68 | 51 | 77.15% | 99.37% | 19 / 15 |
| Q5_K_M | 57 | 83 | 76 | 34 | 67 | 56 | 75.32% | 97.02% | 41 / 28 |
| Q4_K_M | 46 | 69 | 51 | 33 | 63 | 48 | 64.65% | 83.27% | 97 / 21 |

Q4_K_M loses 12.99 macro percentage points, including 36 net correct reasoning items (87 to 51). Q5_K_M loses 2.31 macro points; its instruction score gains seven net correct items while reasoning loses eleven. That gain is specific to the tested items, not evidence of improved general intelligence.

Paired, within-suite item bootstrap intervals for macro change relative to reference (5,000 draws, seed 901): Q8_0 −2.36 to +1.32 pp; Q5_K_M −5.16 to +0.49 pp; Q4_K_M −16.53 to −9.54 pp. These are conditional item-resampling intervals on the fixed workload, not random-run or cross-model uncertainty.

## Hardware and distortion

| Quant | Decode tok/s (SD) | Prefill tok/s (SD) | 8k CUDA buffers (MiB) | 32k CUDA buffers (MiB) | PPL ratio | Mean KL |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 89.1 (2.2) | 8,204.0 (1,310.8) | 1,911.8 | 2,511.8 | — | — |
| Q8_0 | 164.1 (1.3) | 6,936.3 (1,111.2) | 1,134.0 | 1,734.0 | 1.002476 | 0.002125 |
| Q5_K_M | 223.2 (1.3) | 6,709.0 (1,697.1) | 856.0 | 1,456.0 | 1.032422 | 0.030512 |
| Q4_K_M | 206.8 (2.7) | 5,705.4 (594.2) | 785.7 | 1,385.7 | 1.098390 | 0.102227 |

Q5_K_M is a useful tradeoff on this T4: 2.51× reference decoding throughput, 55.2% lower measured 8k CUDA buffers, and only 70.3 MiB more than Q4_K_M at either context. On this measured workload Q5_K_M decodes faster than Q4_K_M; this is not a claim about other GPUs. Prefill is slower than the reference in all three compressed variants. Q8_0 sacrifices less accuracy if quality is the priority.

Speed measurements use three repetitions with all layers requested (`ngl=99`); both memory contexts reported 25/25 layers on GPU. The task server uses the ordinary fit-enabled benchmark settings, and the saved run does not separately attest actual layer placement during task inference. CUDA buffer totals exclude other memory. KL is calculated against the encoded reference log probabilities on 40 fixed Wikitext chunks and is only comparable within this ladder.

## Protocol and limits

Kaggle saved version 25, version ID 389314040, harness revision `2ef0a0a`, llama.cpp b13350 (557d16642), Tesla T4, 32,768 context, four slots, serial long-context requests, thinking disabled. The independent audit checked archive SHA-256, complete item IDs, boolean scores, input/scorer fingerprints, model revision, task settings, GPU/build and aggregate metrics. The community conversion uses an unverified calibration recipe; differences across checkpoints cannot isolate architecture or quantization alone.

To reproduce the table and paired intervals from the public release, run from the repository root:

```python
import csv, random
from pathlib import Path
from statistics import mean

counts = [80, 120, 120, 36, 80, 80]
def read(variant):
    rows = list(csv.DictReader(Path(f"scores/4_{variant}.csv").open()))
    return [[int(r["ok"]) for r in rows if int(r["suite_id"]) == s]
            for s in range(6)]

reference = read(0)
for variant in range(4):
    current = read(variant)
    paired = [[a-b for a, b in zip(x, y)]
              for x, y in zip(current, reference)]
    rng = random.Random(901)
    bootstrap = sorted(100 * mean(mean(rng.choices(d, k=len(d)))
                                  for d in paired) for _ in range(5000))
    macro = 100 * mean(map(mean, current))
    retention = 100 * macro / (100 * mean(map(mean, reference)))
    print(variant, list(map(sum, current)), macro, retention,
          sum(d.count(-1) for d in paired), sum(d.count(1) for d in paired),
          bootstrap[125], bootstrap[4874])
```

Memory, throughput and distortion values are in the corresponding four manifest records (model ID 4). The public data cannot independently regrade the original generated responses. This is a measured ladder, not a frozen independent-family prediction test.
