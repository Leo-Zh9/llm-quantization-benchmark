# Qwen3.5: 2B versus 4B

The 2B and 4B checkpoints share an uploader, twelve named quantization formats, and the frozen 516-item serial evaluation protocol. Both references use the uploader's BF16 GGUF converted to F16 on T4. This comparison measures how strongly each checkpoint reacts to compression; it cannot isolate parameter count from other training, architecture and quantization-recipe differences.

## Accuracy by format

Macro accuracy weights the six suites equally. Deltas are percentage points against that checkpoint's own reference; losses count previously correct items that fail.

| Format | 2B macro % | Delta | Lost/gained | 4B macro % | Delta | Lost/gained |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 76.32 | 0.00 | 0/0 | 92.71 | 0.00 | 0/0 |
| Q8_0 | 75.69 | -0.63 | 20/17 | 92.71 | 0.00 | 10/10 |
| Q6_K | 74.58 | -1.74 | 36/25 | 92.85 | +0.14 | 11/12 |
| Q5_K_M | 75.42 | -0.90 | 38/31 | 92.43 | -0.28 | 14/12 |
| UD-Q4_K_XL | 72.01 | -4.31 | 57/33 | 91.39 | -1.32 | 19/12 |
| Q4_K_M | 69.72 | -6.60 | 71/32 | 92.22 | -0.49 | 16/13 |
| IQ4_XS | 74.17 | -2.15 | 46/34 | 90.42 | -2.29 | 23/11 |
| Q3_K_M | 67.36 | -8.96 | 91/41 | 90.35 | -2.36 | 29/17 |
| UD-IQ3_XXS | 57.92 | -18.40 | 130/25 | 86.25 | -6.46 | 50/16 |
| UD-Q2_K_XL | 50.90 | -25.42 | 171/30 | 81.67 | -11.04 | 71/11 |
| UD-IQ2_M | 37.94 | -38.38 | 224/16 | 78.54 | -14.17 | 90/14 |
| UD-IQ2_XXS | 15.42 | -60.90 | 333/5 | 38.75 | -53.96 | 316/7 |

Q4_K_M loses 71 of the 2B reference's 382 passes (18.6%), versus 16 of 475 (3.4%) for 4B. The effect is not universal across formats: IQ4_XS has a similar macro drop for both, and retains substantially more of the 2B score than Q4_K_M despite smaller weights. Qwen 2B UD-IQ2_XXS returns no correct tool calls (0/80); 4B still gets 18/80. These are graded outcomes, not request failures.

### Q4_K_M by capability

| Suite | 2B ref → Q4 | Delta pp | 4B ref → Q4 | Delta pp |
|---|---:|---:|---:|---:|
| Coding | 47 → 40 /80 | -8.75 | 73 → 74 /80 | +1.25 |
| Math | 95 → 84 /120 | -9.17 | 109 → 108 /120 | -0.83 |
| Reasoning | 84 → 73 /120 | -9.17 | 113 → 112 /120 | -0.83 |
| Needle retrieval | 36 → 36 /36 | 0.00 | 36 → 36 /36 | 0.00 |
| Tools | 66 → 59 /80 | -8.75 | 77 → 78 /80 | +1.25 |
| Instruction following | 54 → 51 /80 | -3.75 | 67 → 64 /80 | -3.75 |

A paired, suite-stratified bootstrap (10,000 draws, seed 20261227) samples the same item indices across both checkpoints and their references. The difference in Q4_K_M macro deltas (2B minus 4B) is -6.11 pp, with a descriptive 95% interval of [-10.00, -2.29]. Q8_0 and Q5_K_M both differ by -0.63 pp (intervals [-3.06, 1.74] and [-3.75, 2.43]). IQ4_XS differs by +0.14 pp [-3.47, 3.61]. These intervals describe variation over the chosen items, not variation across independent model families or inference replicates.

## Memory and speed

| Checkpoint / format | Macro % | CUDA GiB at 8k / 32k | Generation tok/s |
|---|---:|---:|---:|
| 2B BF16 | 76.32 | 3.68 / 3.98 | 60.4 |
| 2B Q5_K_M | 75.42 | 1.50 / 1.80 | 90.2 |
| 2B Q4_K_M | 69.72 | 1.35 / 1.66 | 98.7 |
| 2B IQ4_XS | 74.17 | 1.25 / 1.56 | 133.7 |
| 4B Q4_K_M | 92.22 | 2.92 / 3.70 | 60.0 |

On this T4, 4B Q4_K_M scores 15.90 points higher than 2B BF16, uses less reported CUDA memory at both contexts and delivers similar generation throughput. Conversely, 2B IQ4_XS is an attractive low-memory option on these observed workloads. CUDA buffers exclude host RAM and other process allocations; the generation benchmark is not end-to-end latency.

## Prediction update

Rerun the [initial exploratory procedure](divergence-prediction-exploration.md) on the five currently audited checkpoints, holding out entire Qwen-family groups where appropriate. The simple format baseline still has lower aggregate MAE than either normalized divergence feature.

| Split / target | Format only | + normalized KL | + normalized disagreement |
|---|---:|---:|---:|
| Checkpoint / loss | 3.528 | 6.247 | 6.065 |
| Checkpoint / macro delta | 1.412 | 2.385 | 2.164 |
| Family / loss | 3.106 | 6.222 | 5.299 |
| Family / macro delta | 1.289 | 1.972 | 1.910 |

MAE in percentage points across 15 non-reference configurations (three shared formats per checkpoint), equally weighted by configuration. Still exploratory development evidence, with only four independent families. Further checkpoints and preregistered holdouts are needed.

Full reports: [2B](qwen3.5-2b.md) and [4B serial](qwen3.5-4b-serial.md).

[Inspect the four GGUF tensor layouts](qwen-tensor-layouts.md) for the measured bit-allocation differences behind these two format names.
