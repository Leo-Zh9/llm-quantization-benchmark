# Retention, conditional losses and gains in the score-only cohort

## Fixed analysis plan

Use only the five already-audited public numeric checkpoints in `scores/`, as validated by `qrc.scores`: Qwen3.5 0.8B (same-family extension), Granite 4.0 H Micro and 1B, LFM2.5 1.2B, and MiniCPM5 1B. Freeze the common three formats (Q8_0, Q5_K_M, Q4_K_M), BF16-derived F16 reference, all six suites and every original item. No raw-response file, prompt, new model run or five-suite outcome is used. Neither historical concurrent Qwen nor the earlier six development checkpoints are part of this numeric-only analysis. Granite, LFM and MiniCPM were independent-family evaluations in the existing protocol; keep that status separate from Qwen and do not refit or change any predictor. The current analysis is retrospective descriptive work, not a new prospective validation.

For each model, format and suite, count reference passes lost and reference misses recovered. Conditional loss is lost/reference passes; conditional gain is recovered/reference misses. For each suite/format report pooled conditional loss (all five checkpoints), mean within-checkpoint conditional loss (equal eligible checkpoints), and independent-family mean (equal Granite, LFM and MiniCPM; average the two Granite checkpoints within the family). A denominator of zero is undefined, not zero. Report eligible family counts for conditional gains. Also report equal independent-family mean discordance and absolute accuracy delta. All three formats and six suites are included, without selecting rows by effect size.

For each checkpoint/format report six-suite equal-weight macro baseline/accuracy/retention, lost/gained/discordant counts, and decompose retention exactly into loss penalty and gain credit: `100 - 100 * macro_loss / macro_reference + 100 * macro_gain / macro_reference`. Loss and gain macros are suite-wise count/n averages; the denominator is macro reference accuracy. Lower baseline accuracy mechanically magnifies either component, not necessarily improving retention. Count strictly reversed rankings between observed macro retention and observed absolute macro accuracy, among all five checkpoints and separately among the four independent-family checkpoints. Ties do not count as reversals; report pairs tested.

Use 2,000 shared item bootstrap draws, seed 1234, resampling items within each suite and sharing the same sampled indices across every checkpoint and format. The held-out-family conditional-loss intervals and each checkpoint's macro-retention intervals use percentile indexed 95% bounds (floor/ceil). Fixed originally eligible checkpoints for conditional intervals; skip draws with zero denominators and report usable count. If fewer than 95% are usable, omit interval rather than impute. These intervals are conditional on the evaluated models, exact items, single runs and formats; they do not constitute uncertainty across architecture families or repeated executions. No causal conclusions about model size or bit width. The analysis will not modify source data or earlier reports.

## Findings

- Reasoning is the most fragile measured workload in the independent-family group at all three formats: the Q4 mean loss of reference passes is 35.86% [29.47, 42.32], but the net delta is only -13.33 points because some previously missed items are recovered. At Q4, coding and math lose 20.95% and 17.31% of reference passes, respectively. These are conditional loss percentages, not absolute accuracy or universally predictable sensitivities.
- Pooled and equally checkpoint-weighted loss differ by at most 1.53 percentage points (Q4 tools). Which checkpoints count matters much more in that suite: Q4 tools loss is 11.67% pooled across the entire score-only cohort, 13.20% equally checkpoint-weighted, and 4.05% [1.80, 6.85] in the equally weighted independent families. The Qwen 0.8B extension loses 33 of 62 reference tool passes (53.23%); the four independent checkpoints lose 1/79, 1/73, 0/77 and 7/69, respectively. The independent-family row is not a guarantee for another checkpoint.
- High net retention can hide substantial outcome changes. Qwen 0.8B Q5 retains 99.78% of macro accuracy yet loses 43 reference passes, recovers 44 misses and changes 87/516 outcomes. Its loss penalty is 11.35 retention points and the gain credit is 11.14. Neither the near-100% ratio nor a recovered answer establishes preserved reasoning on the same items. Lower baseline accuracy magnifies both terms by division, so it does not mechanically guarantee higher retention; gains can offset losses. Granite 1B Q4 retains 98.67%, versus 94.73% for Granite Micro Q4, but its absolute macro accuracy is lower (74.12% versus 78.70%). Across the five models, retention and absolute accuracy strictly reverse 13/30 model pairs over the three formats (9/18 within independent checkpoints). These are descriptive point-estimate reversals with overlapping uncertainty in some comparisons, not stable statistical rankings.
- The 36-item long-context suite has ceiling effects and few reference misses. Its low losses and sometimes high conditional gains do not establish robust retrieval on harder prompts or longer contexts; only two of the three independent families have eligible reference misses. Gains/discordance are separately reported; intervals quantify item-mix sensitivity for losses and macro retention only. No between-model random-effects claim or inference about architecture-specific causality is supported.

The practical consequence: include absolute accuracy, reference-pass loss, recovered misses and discordance together when recommending a quantization. Prefer task- and checkpoint-specific evidence over a pooled retention rank.

## Reproduce

Run `python -m qrc.score_retention` from the repository root. The script validates the fixed public score-only manifest and exact CSV byte set, then prints the tables below deterministically. Source score tree `dff234dd66b7a53b726c59e36bf7c5cd89b357cd` (public commit `fb3b222021eaf2a2884b53299bc09590f0746d03`); manifest SHA256 `4ad6846f502ad2ac474ac10efc817d53947d8cf0c9f4c5c232ed1a7273bc327d`. These are derived scores, not independently regraded raw responses. The source predictor and held-out protocol are unchanged.

<!-- BEGIN GENERATED TABLES -->
| Format | Suite | Pooled loss % | Equal checkpoint loss % | Independent family loss % (95% interval) | Family gain % (eligible families) | Family discordance % | Family delta pp |
|---|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | coding | 2.36 | 3.10 | 2.35 [0.25, 5.27] | 4.08 (3) | 2.71 | -0.21 |
| Q8_0 | math | 4.45 | 4.42 | 5.10 [2.72, 7.83] | 10.80 (3) | 6.81 | -0.69 |
| Q8_0 | reasoning | 13.98 | 14.23 | 12.80 [8.36, 17.60] | 11.76 (3) | 12.22 | -0.28 |
| Q8_0 | longctx | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 (2) | 0.00 | 0.00 |
| Q8_0 | tools | 1.11 | 1.14 | 1.15 [0.00, 2.71] | 0.00 (3) | 1.04 | -1.04 |
| Q8_0 | instruct | 6.91 | 7.24 | 5.57 [2.33, 9.32] | 11.87 (3) | 7.71 | -0.21 |
| Q5_K_M | coding | 8.66 | 9.98 | 8.33 [4.06, 13.37] | 12.54 (3) | 9.17 | -2.08 |
| Q5_K_M | math | 10.30 | 10.93 | 11.29 [7.69, 15.44] | 22.51 (3) | 14.58 | -1.81 |
| Q5_K_M | reasoning | 20.50 | 21.84 | 23.68 [17.36, 30.57] | 17.55 (3) | 19.72 | -3.06 |
| Q5_K_M | longctx | 1.74 | 1.70 | 2.34 [0.00, 5.22] | 37.50 (2) | 3.24 | -1.39 |
| Q5_K_M | tools | 2.50 | 2.71 | 2.36 [0.48, 4.40] | 3.03 (3) | 2.50 | -1.67 |
| Q5_K_M | instruct | 6.18 | 6.73 | 2.69 [1.00, 4.88] | 17.06 (3) | 7.29 | 3.54 |
| Q4_K_M | coding | 18.50 | 19.44 | 20.95 [14.15, 28.13] | 11.54 (3) | 17.92 | -10.42 |
| Q4_K_M | math | 17.10 | 18.14 | 17.31 [12.89, 22.04] | 22.01 (3) | 18.47 | -6.81 |
| Q4_K_M | reasoning | 34.16 | 33.37 | 35.86 [29.47, 42.32] | 13.98 (3) | 25.83 | -13.33 |
| Q4_K_M | longctx | 2.33 | 2.31 | 3.85 [0.93, 7.66] | 22.50 (2) | 5.09 | -2.31 |
| Q4_K_M | tools | 11.67 | 13.20 | 4.05 [1.80, 6.85] | 8.59 (3) | 4.17 | -2.92 |
| Q4_K_M | instruct | 8.00 | 8.17 | 6.79 [3.36, 10.82] | 10.41 (3) | 7.92 | -1.67 |

### Within-checkpoint conditional losses (%)

| Checkpoint | Format | coding | math | reasoning | longctx | tools | instruct |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen3.5-0.8b | Q8_0 | 7.69 | 3.23 | 21.33 | 0.00 | 1.61 | 15.22 |
| qwen3.5-0.8b | Q5_K_M | 19.23 | 16.13 | 20.00 | 0.00 | 6.45 | 19.57 |
| qwen3.5-0.8b | Q4_K_M | 23.08 | 29.03 | 33.33 | 0.00 | 53.23 | 13.04 |
| granite-4.0-h-micro | Q8_0 | 1.49 | 3.77 | 7.69 | 0.00 | 1.27 | 4.92 |
| granite-4.0-h-micro | Q5_K_M | 4.48 | 4.72 | 6.15 | 0.00 | 0.00 | 4.92 |
| granite-4.0-h-micro | Q4_K_M | 10.45 | 10.38 | 12.31 | 0.00 | 1.27 | 13.11 |
| lfm2.5-1.2b-instruct | Q8_0 | 4.65 | 5.81 | 16.67 | 0.00 | 1.37 | 6.35 |
| lfm2.5-1.2b-instruct | Q5_K_M | 9.30 | 15.12 | 33.33 | 0.00 | 2.74 | 0.00 |
| lfm2.5-1.2b-instruct | Q4_K_M | 23.26 | 13.95 | 33.33 | 3.23 | 1.37 | 4.76 |
| granite-4.0-h-1b | Q8_0 | 0.00 | 3.41 | 15.09 | 0.00 | 0.00 | 3.57 |
| granite-4.0-h-1b | Q5_K_M | 6.90 | 4.55 | 30.19 | 2.94 | 0.00 | 7.14 |
| granite-4.0-h-1b | Q4_K_M | 12.07 | 9.09 | 39.62 | 0.00 | 0.00 | 1.79 |
| minicpm5-1b | Q8_0 | 1.67 | 5.88 | 10.34 | 0.00 | 1.45 | 6.12 |
| minicpm5-1b | Q5_K_M | 10.00 | 14.12 | 19.54 | 5.56 | 4.35 | 2.04 |
| minicpm5-1b | Q4_K_M | 28.33 | 28.24 | 48.28 | 8.33 | 10.14 | 8.16 |

### Same-family Qwen extension

| Checkpoint | Format | Ref macro % | Quant macro % | Retention % (95% interval) | Loss penalty pp | Gain credit pp | Lost / gained / discordant |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen3.5-0.8b | Q8_0 | 63.61 | 62.85 | 98.80 [95.10, 102.49] | 7.21 | 6.00 | 28 / 23 / 51 |
| qwen3.5-0.8b | Q5_K_M | 63.61 | 63.47 | 99.78 [95.02, 104.82] | 11.35 | 11.14 | 43 / 44 / 87 |
| qwen3.5-0.8b | Q4_K_M | 63.61 | 54.86 | 86.24 [80.82, 91.68] | 24.13 | 10.37 | 88 / 41 / 129 |

### Independent-family checkpoints

| Checkpoint | Format | Ref macro % | Quant macro % | Retention % (95% interval) | Loss penalty pp | Gain credit pp | Lost / gained / discordant |
|---|---|---:|---:|---:|---:|---:|---:|
| granite-4.0-h-micro | Q8_0 | 83.08 | 82.31 | 99.08 [97.29, 101.00] | 2.76 | 1.84 | 14 / 10 / 24 |
| granite-4.0-h-micro | Q5_K_M | 83.08 | 83.40 | 100.39 [98.11, 102.76] | 3.01 | 3.40 | 15 / 16 / 31 |
| granite-4.0-h-micro | Q4_K_M | 83.08 | 78.70 | 94.73 [92.07, 97.30] | 7.19 | 1.92 | 35 / 10 / 45 |
| lfm2.5-1.2b-instruct | Q8_0 | 69.42 | 68.80 | 99.10 [96.54, 101.87] | 4.50 | 3.60 | 19 / 17 / 36 |
| lfm2.5-1.2b-instruct | Q5_K_M | 69.42 | 68.80 | 99.10 [95.78, 102.68] | 7.20 | 6.30 | 33 / 29 / 62 |
| lfm2.5-1.2b-instruct | Q4_K_M | 69.42 | 66.37 | 95.60 [91.88, 99.61] | 10.07 | 5.67 | 41 / 23 / 64 |
| granite-4.0-h-1b | Q8_0 | 75.12 | 75.67 | 100.74 [98.46, 102.97] | 2.59 | 3.33 | 13 / 15 / 28 |
| granite-4.0-h-1b | Q5_K_M | 75.12 | 74.21 | 98.80 [95.39, 102.34] | 6.53 | 5.33 | 29 / 23 / 52 |
| granite-4.0-h-1b | Q4_K_M | 75.12 | 74.12 | 98.67 [95.50, 102.25] | 7.58 | 6.26 | 37 / 28 / 65 |
| minicpm5-1b | Q8_0 | 77.64 | 77.15 | 99.37 [96.99, 101.82] | 3.85 | 3.22 | 19 / 15 / 34 |
| minicpm5-1b | Q5_K_M | 77.64 | 75.32 | 97.02 [93.36, 100.62] | 9.06 | 6.08 | 41 / 28 / 69 |
| minicpm5-1b | Q4_K_M | 77.64 | 64.65 | 83.27 [79.03, 87.65] | 21.11 | 4.38 | 97 / 21 / 118 |

| Format | Reversed model pairs (all) | Reversed pairs (independent only) |
|---|---:|---:|
| Q8_0 | 4/10 | 4/6 |
| Q5_K_M | 6/10 | 3/6 |
| Q4_K_M | 3/10 | 2/6 |

<!-- END GENERATED TABLES -->
