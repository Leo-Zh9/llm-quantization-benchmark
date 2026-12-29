# Do quantized models lose the same items?

The five-suite [Qwen3 1.7B](qwen3-1.7b-noncoding.md), [EXAONE 4.0 1.2B](exaone4-1.2b-noncoding.md) and [Nemotron 3 Nano 4B](nemotron-3-nano-4b-noncoding.md) ladders let us check whether two models lose the same previously correct items after quantization. The Qwen–EXAONE comparison was already examined before the Nemotron results; we then fixed the two Nemotron comparisons and Q4 as the primary contrast before seeing Nemotron scores. That was an internal analysis plan, not a public preregistration. Q5 is descriptive throughout. We report both Nemotron pairs regardless of outcome.

The [three original score-only archives](../noncoding-scores/README.md) share the same frozen inputs, scorer digests, task settings, suite IDs and ordered numeric item IDs. Model templates and quantization recipes can differ. We compare only the four-condition noncoding ladders, excluding the controlled Qwen3.5 study and all historical six-suite scores. Neither model's initially incorrect items nor gains enter this loss-only analysis.

## Method

For each model pair and suite, restrict to the N items correct in **both** BF16-derived F16 references. A and B count how many of those items the first and second models lose at the compared quant; O counts their intersection. Under independently assigned uniform loss positions, conditional on those margins and within that suite, the expected overlap is E = A × B / N. Report excess O − E and Jaccard O / (A + B − O); undefined denominators are NA. Sum counts and expectations within a model pair, not across pairs. The aggregate Jaccard uses summed loss counts. The aggregate expectation is the sum of suite-specific expectations, not a pooled A × B / N calculation.

For orientation, the exact conditional upper tail is the probability of at least the observed overlap, convolving the five within-suite hypergeometric distributions. This hypothetical null assumes exchangeable items within each suite and independent loss assignments across suites conditional on their margins. Real tasks need not meet those assumptions (e.g. related question structures), and the pairs share models and items. These tails are descriptive comparisons with that null, not calibrated general-population significance tests. The two planned Nemotron Q4 tails are also shown with a Holm adjustment across exactly those two pairs; no adjustment is applied to the earlier exploratory comparison or Q5.

## Pair totals

| Quant | Pair | N | A | B | O | E | O − E | Jaccard | Conditional tail | Holm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M | Qwen–EXAONE | 295 | 35 | 16 | 6 | 2.518 | 3.482 | 0.133 | 0.0202 | NA |
| Q4_K_M | Qwen–Nemotron | 290 | 29 | 4 | 1 | 0.588 | 0.412 | 0.031 | 0.4843 | 0.9686 |
| Q4_K_M | EXAONE–Nemotron | 306 | 15 | 5 | 0 | 0.232 | -0.232 | 0.000 | 1.0000 | 1.0000 |
| Q5_K_M | Qwen–EXAONE | 295 | 24 | 12 | 4 | 2.033 | 1.967 | 0.125 | 0.1162 | NA |
| Q5_K_M | Qwen–Nemotron | 290 | 18 | 4 | 1 | 0.356 | 0.644 | 0.048 | 0.3166 | NA |
| Q5_K_M | EXAONE–Nemotron | 306 | 14 | 4 | 1 | 0.371 | 0.629 | 0.059 | 0.3329 | NA |


The exploratory Qwen–EXAONE Q4 comparison overlaps on six of 45 union-loss items, versus 2.52 expected overlaps under the conditional null. The two planned Nemotron Q4 comparisons do not replicate that degree of overlap: Qwen–Nemotron overlaps on one item (0.59 expected), while EXAONE–Nemotron overlaps on none (0.23 expected). Their low expected counts leave little room for a useful test, particularly for Nemotron, which loses few jointly correct items. The corresponding Q5 overlaps with Nemotron are just one per pair. These fixed-item results neither establish a transferable loss predictor nor rule out shared sensitivity.

## Suite counts

### Q4_K_M

| Pair | Suite | N | A | B | O | E | O − E | Jaccard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen–EXAONE | Math | 85 | 8 | 7 | 3 | 0.659 | 2.341 | 0.250 |
| Qwen–EXAONE | Reasoning | 54 | 17 | 4 | 1 | 1.259 | -0.259 | 0.050 |
| Qwen–EXAONE | Long ctx | 36 | 2 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Qwen–EXAONE | Tools | 70 | 2 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Qwen–EXAONE | Instruction | 50 | 6 | 5 | 2 | 0.600 | 1.400 | 0.222 |
| Qwen–Nemotron | Math | 85 | 9 | 1 | 0 | 0.106 | -0.106 | 0.000 |
| Qwen–Nemotron | Reasoning | 44 | 10 | 2 | 1 | 0.455 | 0.545 | 0.091 |
| Qwen–Nemotron | Long ctx | 36 | 2 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Qwen–Nemotron | Tools | 73 | 2 | 1 | 0 | 0.027 | -0.027 | 0.000 |
| Qwen–Nemotron | Instruction | 52 | 6 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| EXAONE–Nemotron | Math | 89 | 5 | 2 | 0 | 0.112 | -0.112 | 0.000 |
| EXAONE–Nemotron | Reasoning | 50 | 6 | 1 | 0 | 0.120 | -0.120 | 0.000 |
| EXAONE–Nemotron | Long ctx | 36 | 0 | 0 | 0 | 0.000 | 0.000 | NA |
| EXAONE–Nemotron | Tools | 72 | 0 | 2 | 0 | 0.000 | 0.000 | 0.000 |
| EXAONE–Nemotron | Instruction | 59 | 4 | 0 | 0 | 0.000 | 0.000 | 0.000 |

### Q5_K_M

| Pair | Suite | N | A | B | O | E | O − E | Jaccard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen–EXAONE | Math | 85 | 5 | 2 | 0 | 0.118 | -0.118 | 0.000 |
| Qwen–EXAONE | Reasoning | 54 | 12 | 7 | 3 | 1.556 | 1.444 | 0.188 |
| Qwen–EXAONE | Long ctx | 36 | 0 | 0 | 0 | 0.000 | 0.000 | NA |
| Qwen–EXAONE | Tools | 70 | 1 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Qwen–EXAONE | Instruction | 50 | 6 | 3 | 1 | 0.360 | 0.640 | 0.125 |
| Qwen–Nemotron | Math | 85 | 6 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| Qwen–Nemotron | Reasoning | 44 | 5 | 2 | 1 | 0.227 | 0.773 | 0.167 |
| Qwen–Nemotron | Long ctx | 36 | 0 | 0 | 0 | 0.000 | 0.000 | NA |
| Qwen–Nemotron | Tools | 73 | 1 | 1 | 0 | 0.014 | -0.014 | 0.000 |
| Qwen–Nemotron | Instruction | 52 | 6 | 1 | 0 | 0.115 | -0.115 | 0.000 |
| EXAONE–Nemotron | Math | 89 | 3 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| EXAONE–Nemotron | Reasoning | 50 | 8 | 2 | 1 | 0.320 | 0.680 | 0.111 |
| EXAONE–Nemotron | Long ctx | 36 | 0 | 0 | 0 | 0.000 | 0.000 | NA |
| EXAONE–Nemotron | Tools | 72 | 0 | 1 | 0 | 0.000 | 0.000 | 0.000 |
| EXAONE–Nemotron | Instruction | 59 | 3 | 1 | 0 | 0.051 | -0.051 | 0.000 |



## Reproduce

From the repository root:

```bash
python -m qrc.noncoding_loss_overlap
```

The script accepts only the exact three pinned public archives, validates their source and score receipts, then aligns numeric score rows by suite and index. The null convolution uses rational arithmetic. Fractional outputs are displayed as decimals.

One ladder per checkpoint and a fixed set of tasks cannot establish a general quantization mechanism. Conditioning on both references changes the population across pairs; a pair with smaller N or smaller loss margins can have lower overlap even if models share some vulnerable capabilities. Gains, baseline difficulty, model size and format-specific recipes need separate analyses. This comparison is not an estimate of coding loss or a refit of the historical predictors.
