# How many items would a finer quantization comparison need?

## Retrospective analysis scope

Use the five existing public score-only checkpoints validated by `qrc.score_retention.load`, without raw responses, new inference or changes to earlier predictors or frozen protocols. Include all six suites and common Q8_0, Q5_K_M and Q4_K_M formats against their reference. The four held-out checkpoints from the earlier evaluation form one descriptive group. This includes two Granite checkpoints, so these are not four independent families. Qwen 0.8B is a separate same-family extension. For each group, suite and format, use the largest observed paired discordance fraction among its checkpoints, without pooling repeated items. All checkpoints use the same suite sizes, so the largest count also gives the largest per-cell Wilson bound.

For a future item sampled from a similar workload on a fixed checkpoint, define the paired accuracy difference D as quantized correctness minus reference correctness. D is −1, 0 or 1, its mean is the signed accuracy difference (multiply by 100 for percentage points, rather than relative retention), and Var(D) = p − E(D)² ≤ p, where p is the fraction of discordant outcomes. For nominal two-sided 95% normal-approximation half-width h, use `ceil(1.959963984540054² * p / h²)` with a minimum integer count of one. Compare observed discordance against a one-sided 95% Wilson upper sensitivity scenario (z = 1.6448536269514722). This is an exploratory per-cell pilot calculation; selecting a maximum does not produce a simultaneous confidence guarantee across models, suites or formats. Neither scenario bounds another checkpoint's discordance.

Use fixed 5- and 2-absolute-percentage-point targets. Show the pilot's corresponding nominal half-width from the upper scenario, and total per-suite counts for each quant/group. To illustrate a single shared future item set, take the maximum upper-scenario count across all formats and both groups for each suite, then sum across suites. These totals count unique paired items per checkpoint, not the number of model responses or additional items automatically required. Do not select rows by effect size or infer architecture-family uncertainty.

## Findings

The existing 516 items support exact descriptive comparisons on those frozen items. Fine-grained per-suite differences require substantially more evidence if the goal is to estimate differences on future workloads under these illustrative scenarios. For Q4 in the held-out group, a nominal 5-point half-width corresponds to 1,886 total items with observed discordance or 2,626 in the upper scenario; for 2 points those counts are 11,767 and 16,405. A single shared item set spanning the three formats and both groups would total 3,291 or 20,559 items in the upper scenarios, compared with the current 516.

Reasoning and tool calling illustrate why equal counts need not yield equal precision. At Q4, held-out-checkpoint reasoning had maximum discordance of 48/120 (40%), implying a 12.3-point nominal pilot half-width using the upper scenario. Qwen tool calling had 34/80 discordant outcomes, giving 15.8 points. At the other extreme, Q8 long-context comparisons had 0/36 discordant items, but the one-sided Wilson upper scenario is 7.0%, corresponding to 108 or 672 items. An observed-discordance count of one in that zero case is only the minimum-integer arithmetic result, not a suggested experimental sample size.

These are prospective design sensitivities based on a retrospective fixed cohort, not new confidence intervals, tests of equivalence, estimates of significance or power, or requirements for publication. They assume independent, identically distributed items within a future suite, an assumption not established for related synthetic fixtures or potentially overlapping long-context items. Repeated evaluations on the same items may improve measurement of execution variability but do not increase the independent item sample size. A larger sample addresses item uncertainty for a fixed checkpoint; it does not establish generalization to new model families, calibration runs or hardware.

The reported targets apply to absolute accuracy change **per suite**. A macro-accuracy difference combines suite-specific estimates and can have different precision, while a retention ratio has another denominator. Do not interpret these summed targets as a macro-accuracy or retention confidence interval. The normal approximation can be inaccurate for rare discordance and small counts, including the zero-discordance pilot case. The counts are exploratory, conditional on the pilot variability scenario, not guarantees of future coverage or achieved precision. The existing benchmark and already-frozen prospective protocols are unchanged.

## Reproduce

Run `python -m qrc.precision_plan` from the repository root. The script reuses the public numeric-only validator, requiring the exact manifest and CSV byte set before deriving any table. Score dataset subtree `dff234dd66b7a53b726c59e36bf7c5cd89b357cd`; manifest SHA256 `4ad6846f502ad2ac474ac10efc817d53947d8cf0c9f4c5c232ed1a7273bc327d`. Source commit `614f66cab6b066fae37bdea51c9d6b1a52326d19`, repository root tree `2db64fb2a82c36b3c6c4f0ed4984a7fe516147a5`. No new model results were generated.

<!-- BEGIN GENERATED TABLES -->
| Format | Suite | Pilot n | Held-out max discordance / n | Upper % | Nominal pilot h (pp) | Observed n 5/2pp | Upper n 5/2pp | Qwen discordance / n | Upper % | Nominal pilot h (pp) | Observed n 5/2pp | Upper n 5/2pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | coding | 80 | 3/80 (3.8%) | 9.0 | 6.6 | 58/361 | 139/867 | 3/80 (3.8%) | 9.0 | 6.6 | 58/361 | 139/867 |
| Q8_0 | math | 120 | 11/120 (9.2%) | 14.4 | 6.8 | 141/881 | 222/1388 | 7/120 (5.8%) | 10.4 | 5.8 | 90/561 | 161/1001 |
| Q8_0 | reasoning | 120 | 20/120 (16.7%) | 23.0 | 8.6 | 257/1601 | 354/2208 | 25/120 (20.8%) | 27.5 | 9.4 | 321/2001 | 424/2645 |
| Q8_0 | longctx | 36 | 0/36 (0.0%) | 7.0 | 8.6 | 1/1 | 108/672 | 0/36 (0.0%) | 7.0 | 8.6 | 1/1 | 108/672 |
| Q8_0 | tools | 80 | 1/80 (1.2%) | 5.4 | 5.1 | 20/121 | 84/520 | 3/80 (3.8%) | 9.0 | 6.6 | 58/361 | 139/867 |
| Q8_0 | instruct | 80 | 8/80 (10.0%) | 16.9 | 9.0 | 154/961 | 260/1623 | 13/80 (16.2%) | 24.1 | 10.8 | 250/1561 | 371/2317 |
| Q5_K_M | coding | 80 | 9/80 (11.2%) | 18.4 | 9.4 | 173/1081 | 283/1765 | 7/80 (8.8%) | 15.4 | 8.6 | 135/841 | 237/1478 |
| Q5_K_M | math | 120 | 22/120 (18.3%) | 24.8 | 8.9 | 282/1761 | 382/2384 | 23/120 (19.2%) | 25.7 | 9.1 | 295/1841 | 396/2472 |
| Q5_K_M | reasoning | 120 | 29/120 (24.2%) | 31.1 | 10.0 | 372/2321 | 479/2989 | 32/120 (26.7%) | 33.8 | 10.4 | 410/2561 | 519/3243 |
| Q5_K_M | longctx | 36 | 2/36 (5.6%) | 15.5 | 12.8 | 86/534 | 238/1486 | 0/36 (0.0%) | 7.0 | 8.6 | 1/1 | 108/672 |
| Q5_K_M | tools | 80 | 4/80 (5.0%) | 10.7 | 7.2 | 77/481 | 165/1026 | 9/80 (11.2%) | 18.4 | 9.4 | 173/1081 | 283/1765 |
| Q5_K_M | instruct | 80 | 9/80 (11.2%) | 18.4 | 9.4 | 173/1081 | 283/1765 | 16/80 (20.0%) | 28.3 | 11.7 | 308/1921 | 435/2717 |
| Q4_K_M | coding | 80 | 20/80 (25.0%) | 33.7 | 12.7 | 385/2401 | 518/3236 | 9/80 (11.2%) | 18.4 | 9.4 | 173/1081 | 283/1765 |
| Q4_K_M | math | 120 | 32/120 (26.7%) | 33.8 | 10.4 | 410/2561 | 519/3243 | 32/120 (26.7%) | 33.8 | 10.4 | 410/2561 | 519/3243 |
| Q4_K_M | reasoning | 120 | 48/120 (40.0%) | 47.5 | 12.3 | 615/3842 | 730/4562 | 39/120 (32.5%) | 39.9 | 11.3 | 500/3122 | 613/3828 |
| Q4_K_M | longctx | 36 | 3/36 (8.3%) | 19.1 | 14.3 | 129/801 | 294/1836 | 0/36 (0.0%) | 7.0 | 8.6 | 1/1 | 108/672 |
| Q4_K_M | tools | 80 | 8/80 (10.0%) | 16.9 | 9.0 | 154/961 | 260/1623 | 34/80 (42.5%) | 51.7 | 15.8 | 654/4082 | 795/4965 |
| Q4_K_M | instruct | 80 | 10/80 (12.5%) | 19.8 | 9.8 | 193/1201 | 305/1905 | 15/80 (18.8%) | 26.9 | 11.4 | 289/1801 | 414/2584 |

| Format | Group | Observed n 5pp | Observed n 2pp | Upper n 5pp | Upper n 2pp |
|---|---|---:|---:|---:|---:|
| Q8_0 | Held-out | 631 | 3926 | 1167 | 7278 |
| Q8_0 | Qwen | 778 | 4846 | 1342 | 8369 |
| Q5_K_M | Held-out | 1163 | 7259 | 1830 | 11415 |
| Q5_K_M | Qwen | 1322 | 8246 | 1978 | 12347 |
| Q4_K_M | Held-out | 1886 | 11767 | 2626 | 16405 |
| Q4_K_M | Qwen | 2027 | 12648 | 2732 | 17057 |

| Suite | Existing n | Shared upper n 5pp | Shared upper n 2pp |
|---|---:|---:|---:|
| coding | 80 | 518 | 3236 |
| math | 120 | 519 | 3243 |
| reasoning | 120 | 730 | 4562 |
| longctx | 36 | 294 | 1836 |
| tools | 80 | 795 | 4965 |
| instruct | 80 | 435 | 2717 |
| Total | 516 | 3291 | 20559 |

<!-- END GENERATED TABLES -->
