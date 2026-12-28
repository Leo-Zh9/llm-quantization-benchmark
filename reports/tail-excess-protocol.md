# Does excess tail divergence predict capability loss?

The frozen independent-family predictor adds normalized mean KL to a format-only baseline. Its improvement on evaluated families is small, and it can miss severe task losses. One hypothesis is that averaging divergence across corpus positions hides rare, consequential disruptions. This is a proposed prospective falsification test, not a new validated predictor.

## Fixed feature and training

Use only the 40×512-token Wikitext KL measurements already collected under the frozen protocol. For each shared quantization format q, define

```
tail_excess(q) = log(KL_p99(q) / KL_p99(Q8_0))
               - log(KL_mean(q) / KL_mean(Q8_0))
```

The feature measures relative tail growth beyond mean growth within the same tokenizer and checkpoint. It is zero at Q8. Reject nonpositive or nonfinite inputs without an arbitrary epsilon. Tail excess is not the probability of a catastrophic generation error; the corpus distribution and encoded reference KL may not represent the most fragile output decisions.

Fit only the original six serial development checkpoints (Gemma E2B/E4B, Llama 3B, Ministral 3B, Qwen 2B/4B serial) and Q8_0, Q5_K_M, Q4_K_M. For each target and suite, fit the mean by format, center tail excess within format on these training rows, then use the original shared residual least-squares slope. No new interactions, hyperparameters, thresholds, clipping or feature selection. Compare against the original format-only and normalized-mean-KL predictors calculated on the same training rows. The original predictors and reports are unchanged.

The two aggregate targets remain percentage of reference-correct items lost (undefined if none passed), and equal-six-suite-weighted net macro accuracy delta in percentage points. Report suite-specific targets too, using the existing weighting. The item-consensus probability predictor is unchanged and is not a target of this proposed feature.

## Development diagnostic

Leave one entire family out, including all its checkpoints; train on the other original checkpoints. MAE weights quant/checkpoint rows equally, as in the original predictor. These are development errors, not prospective evidence.

| Target | Suite | Format MAE | + normalized KL | + tail excess |
|---|---|---:|---:|---:|
| loss | all | 3.436 | 5.669 | 6.011 |
| delta | all | 1.189 | 1.502 | 1.764 |
| loss | coding | 2.726 | 3.837 | 3.584 |
| delta | coding | 1.931 | 2.168 | 2.258 |
| loss | math | 3.667 | 5.494 | 6.087 |
| delta | math | 2.111 | 2.440 | 2.802 |
| loss | reasoning | 10.002 | 17.937 | 16.999 |
| delta | reasoning | 3.852 | 5.718 | 5.649 |
| loss | longctx | 0.000 | 0.000 | 0.000 |
| delta | longctx | 0.000 | 0.000 | 0.000 |
| loss | tools | 1.215 | 1.623 | 1.666 |
| delta | tools | 1.743 | 2.660 | 1.996 |
| loss | instruct | 6.139 | 11.374 | 10.020 |
| delta | instruct | 2.028 | 2.488 | 2.554 |

The tail feature performs worse than both comparators on the aggregate development targets. It does not justify replacing the current method. A bounded prospective test can still falsify the hypothesis on genuinely unseen families; do not spend extra GPU time solely to promote this feature.

## Prospectively fixed evaluation

Use the same full six-suite protocol and common three formats for each candidate, a single pinned publisher and source revision, the original scorer/input hashes, T4 and pinned llama.cpp build. Require the BF16-derived F16 reference and Q4_K_M artifact to pass native structured-tool and full-offload compatibility, including all 36 long-context requests, before scoring. An incompatible checkpoint is an exclusion with a stated reason, never a zero score. Do not change prompts, decoding or scoring to make a candidate pass. A changed execution environment must be separately identified and cannot silently become a comparable result.

The ordered viable candidates, determined before their quality outcomes, are:

1. [EXAONE 4.0 1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF), official LG GGUF revision `162446400ea4596377a3ce1d3ddffa32971af0a6`. The four-file ladder, declared 65,536-token context and native tool template (non-thinking configuration) are available; bounded compatibility is still required.
2. [Nemotron 3 Nano 4B](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF), Unsloth GGUF revision `8e81be55c5aa3d63bb82b6ceec62d50805d9e1bb`. Metadata verifies the complete four-file ladder with the same 263 tensor names and shapes and the pinned runtime has a specialized native tool parser. This is not proof of runtime compatibility; require the same bounded preflight.

[Falcon H1 1.5B Instruct](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct-GGUF), official TII revision `0d3a6cfe25fb4eeab0153fb8623aac5b69d6bd0a`, was considered first. Its template is tool-aware but lacks assistant tool-call rendering and the pinned generic analyzer gates tool support. No accuracy outcome was inspected. Exclude unless parser-only evidence establishes native tool support without a template change; do not run a GPU preflight blindly. Falcon is not in the fixed eligible sequence above.

If either eligible candidate is incompatible, the only reserve candidate specified here is Hunyuan 1.8B, conditional on a complete exact metadata audit and compatible reference conversion before any prospective accuracy outcomes. Its source pin is not yet verified, and lowercase BF16 naming may require a source-file conversion compatibility fix. Do not substitute other checkpoints after seeing an accuracy result, and leave the proposed test incomplete if fewer than two independent families qualify.

Granite, Liquid and MiniCPM outcomes are already known. The Qwen3-1.7B experiment is already underway and belongs to the Qwen family; none of these checkpoints may be used to fit, select or validate this prospective feature. SmolLM3 did not pass the native structured-tool compatibility gate and is not eligible for a blind retry.

Primary success requires lower aggregate MAE than both the format baseline and normalized KL for **both** targets in **each** of at least two genuinely untouched families. A tie, higher error, or failure on either target is not a success. Print every individual quant/suite prediction and measured target, all suite MAEs and the aggregate MAEs, including negative results. Freeze the fit before new-family outcomes and do not amend it after seeing them.

Report red flags without tuning: macro delta observed at or below −5 pp but predicted above −5 pp; any suite reference-pass loss at or above 20% but predicted below 20%; opposite nonzero signs for a suite or macro delta. Count these separately for every comparator. Also report the maximum absolute development leave-family-out residual for each target as a descriptive error envelope, not a calibrated prediction interval. Conditional paired item bootstrap intervals for observed outcomes describe task-selection sensitivity only; two new families and four development families do not establish model-level confidence coverage.

## Reproduction

From the repository root:

```sh
python -m qrc.tail_excess
```

This reads the original public development item JSON and numeric KL aggregates; the existing loader uses response content only to reject recorded request errors and derives targets from IDs and boolean scores. No response text is printed or used as a predictive feature. The loader also requires the same 40-chunk KL environment across all six checkpoints. It prints all leave-family-out predictions, the fixed full-development coefficients and MAE for every suite and aggregate. It does not load additional score-only datasets, new-family outcomes or private archives. Do not refit the full-development coefficients on prospective outcomes.
