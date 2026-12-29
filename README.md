# Quantization Benchmark

Every new open-weight model ships with a dozen GGUF quants, and the advice on which one to download is mostly anecdotes and perplexity numbers. Perplexity and KL divergence don't always track what I care about: whether the model still writes working code, gets the math right, calls tools correctly and follows instructions.

The research question is whether cheap measures of quantization damage can predict the loss of specific capabilities across model families and sizes.

## Approach

Every quant in a ladder runs the same tasks on the same llama.cpp build and is compared with its model's own 16-bit reference. Scores are kept per item, so the comparison shows which answers changed and not only how the average moved.

The cheap measures (KL divergence, top-1 disagreement, item difficulty) are tested against the real task outcomes, including on a Granite checkpoint whose outcomes did not exist when the [protocol was frozen](reports/independent-family-test.md).

## Results

The comparable six-suite dataset has 35,088 graded outcomes across 68 configurations (11 checkpoints).

- **No predictor yet replaces running the tasks.** Normalized KL did worse than knowing the quant format alone on the development checkpoints. It did only slightly better in aggregate on three later ones, where it still missed most of a sharp Q4 loss. Item difficulty helps a little, and only for questions already in the benchmark whose reference result on the target model is known. Full numbers and what is untested: [predictor conclusion](reports/predictor-conclusion.md).
- **The same format name can cost very different amounts.** Q4_K_M changed six-suite macro accuracy by -0.49 percentage points on Qwen3.5 4B and -12.99 on MiniCPM5 1B.
- **A flat average can hide changed answers.** Qwen3.5 4B Q8_0 scored 475 of 516, the same as its reference, after [losing 10 correct answers and gaining 10](reports/comparing-models.md).

These come from one greedy run per quant with thinking off, measured on a Tesla T4. They are not significance tests across models.

Five-suite results without coding are kept separate from this dataset: [Qwen3 1.7B](reports/qwen3-1.7b-noncoding.md), [EXAONE 4.0 1.2B](reports/exaone4-1.2b-noncoding.md) and a [controlled Qwen3.5-2B calibration study](reports/qwen3.5-2b-controlled-noncoding.md). In that study the calibration contrasts were +3.28 and +0.67 points of macro accuracy, and both 95% intervals include zero.

## Reproduce

These commands read committed results. They run no model and need no GPU:

```bash
pip install -r requirements.txt
python -m qrc.scores             # verify the 14,448 score-only outcomes
python -m qrc audit qwen3.5-2b   # check one ladder against the frozen inputs
python -m qrc.tail_excess        # format, KL and tail-excess errors, 6 development checkpoints
python -m qrc.minicpm_holdout    # Granite, LFM2.5 and MiniCPM5
```

The [other predictor commands](reports/predictor-conclusion.md#reproduce) are listed with the conclusion. [`site/index.html`](site/index.html) shows accuracy, memory and speed by cohort; open it in a browser from a clone. The test suite (`python -m pytest -q`, with pytest installed) uses Linux system calls; CI runs it on Ubuntu. To run new measurements, see [Adding a model](#adding-a-model).

## Which quant should I download?

Recommended quant per VRAM budget: the smallest file within 1 point of the best quality that fits, leaving 0.5 GB for the desktop, at 8k context. "Quality drops at" is the largest quant that keeps under 95% of the 16-bit reference's task scores overall, or under 85% on any single suite, since one broken skill (say, tool calling) is what bites in practice. Click a model for the full table.

<!-- report:start -->
| Model | Released | Params | 6 GB | 8 GB | 12 GB | 16 GB | 24 GB | Quality drops at | Protocol |
|---|---|---|---|---|---|---|---|---|---|
| [Gemma 4 E2B IT](reports/gemma-4-e2b-it.md) | 2026-04-02 | 2.3B effective / 5.1B total | Q5_K_M | Q5_K_M | Q5_K_M | Q5_K_M | Q5_K_M | none tested | serial; input/scorer hashes recorded |
| [Gemma 4 E4B IT](reports/gemma-4-e4b-it.md) | 2026-04-02 | 4.5B effective / 8B total | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | none tested | serial; input/scorer hashes recorded |
| [Qwen3.5-2B](reports/qwen3.5-2b.md) | 2026-03-02 | 2B dense | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | UD-Q4_K_XL | serial; input/scorer hashes recorded |
| [Qwen3.5-4B (serial)](reports/qwen3.5-4b-serial.md) | 2026-03-02 | 4B dense | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | UD-IQ3_XXS | serial; input/scorer hashes recorded |
| [Qwen3.5-4B](reports/qwen3.5-4b.md) | 2026-03-02 | 4B dense | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | Q4_K_M | UD-IQ3_XXS | legacy / concurrent; input/scorer hashes unrecorded |
| [Ministral 3 3B Instruct](reports/ministral-3-3b-instruct-2512.md) | 2025-12-02 | 3.4B dense | Q5_K_M | Q5_K_M | Q5_K_M | Q5_K_M | Q5_K_M | none tested | serial; input/scorer hashes recorded |
| [Llama 3.2 3B Instruct](reports/llama-3.2-3b-instruct.md) | 2024-09-25 | 3B dense | Q8_0 | BF16 | BF16 | BF16 | BF16 | Q4_K_M | serial; input/scorer hashes recorded |
<!-- report:end -->

## What I measure

For every quant in the published six-suite ladders:

| Column | How |
|---|---|
| VRAM | llama.cpp's own CUDA buffer total (weights + KV cache + compute) at 8k and 32k context, all layers on the GPU |
| tok/s | `llama-bench`, 128-token generation and 512-token prefill, 3 reps |
| KLD, top-1 same | `llama-perplexity --kl-divergence` against the 16-bit reference's encoded log probabilities on 40×512 tokens of wikitext-2 |
| Coding | 80 HumanEval problems, generated code executed against the reference tests |
| Math | 120 GSM8K problems, exact final answer |
| Reasoning | 120 BIG-Bench Hard items (boolean expressions, dates, logical deduction, shuffled objects, multistep arithmetic, web of lies) |
| Long ctx | 36 needle retrievals at 4k/8k/16k tokens: four access codes hidden in wikitext, asked for one |
| Tools | 80 BFCL v4 cases (simple + multiple-function), function name and arguments must match |
| Instr. | 80 IFEval prompts, prompt-level strict |

Quality is reported as the % of the 16-bit reference score each quant keeps. I also report **flips**, the share of items whose pass/fail changed vs the reference. Two quants can have the same average while one quietly breaks a different 8% of answers, and flips catch that. Each model report also shows how many previously correct answers were lost and how many previously incorrect answers were recovered, both overall and by suite. A near-flat score can hide both kinds of changes.

Ground rules:

- Greedy decoding, thinking off, same prompts for every quant. Thinking mode would be more accurate but makes a full ladder take days instead of hours.
- The reference is the uploader's BF16 GGUF converted to F16 for T4 compatibility. It is a 16-bit reference, not FP32 or an independently verified lossless conversion; the source label remains BF16. Quantization comparisons are against that converted reference.
- Published ladders use quants from one uploader per model (named on the model page), as people actually download them. The separate [controlled Qwen3.5-2B study](reports/qwen3.5-2b-controlled-noncoding.md) compares matched layouts with and without calibration.
- The six subsets and their item IDs are frozen in `data/` with a fixed seed. New runs record SHA-256 for each subset, the pinned Wikitext corpus and request/scoring source files; task server settings are also saved. The audit rejects differing fingerprints or settings within a ladder.
- [Scoring sensitivity](reports/scoring-sensitivity.md) checks the effect of exact retrieval and alternative math/tool parsing. Older public response files contain either suffixes or complete normalized responses. The newer public score-only files contain neither.
- Small differences are descriptive, not a statistical significance test. The one-point tie rule is a practical heuristic, not a confidence interval.

## Hardware

Everything runs in a Kaggle notebook on an NVIDIA T4 (16 GB, the same Turing generation as an RTX 2060/2070/2080). VRAM and speed are measured on the T4; CUDA allocator differences, device architecture and offload settings can change both. The memory figure excludes system RAM, and full layer offload can still leave tensors on the host. The budget recommendations use the quality-run GPU measurements, not the best result from a different card. Gemma 4 E2B uses host-side per-layer embedding lookups; its measured CUDA buffers do not describe its full system memory requirement. [Gemma measurement notes](models/gemma-tool-compatibility.md#memory).

## Further experiments

The six pinned serial ladders contain 20,640 outcomes across 40 configurations: the [V1 cross-model comparison](reports/comparing-models.md), [Qwen size comparison](reports/qwen-size-comparison.md) and [Gemma size comparison](reports/gemma-size-comparison.md). The [recommendation-stability analysis](reports/recommendation-stability.md) tests how often the table's file-size and retention rule changes under item resampling. These earlier results include public per-item response files under `results/`.

The [score-only research dataset](scores/README.md) adds 14,448 audited outcomes across 28 configurations: Qwen 0.8B, Granite 4.0 H Micro, LFM2.5 1.2B, Granite 4.0 H 1B and MiniCPM5 1B. That brings the comparable six-suite dataset to **35,088 outcomes across 68 configurations** (11 checkpoints), excluding the historical concurrent Qwen ladder. The newer releases contain exact pass/fail outcomes and aggregate metrics; their generated answers stay in private audit archives. Public scores can reproduce the paired statistics, not independently regrade the answers. The score-only results are separate from the recommendation table above.

- **Prediction:** [Divergence](reports/divergence-prediction-exploration.md), [item loss](reports/item-loss-prediction.md), [uncertainty](reports/item-risk-uncertainty.md) and [precision trajectories](reports/item-trajectories.md) study the six development checkpoints. The [independent-family protocol](reports/independent-family-test.md) freezes the predictors before the Granite run. [Size comparisons across families](reports/size-across-families.md) and [MiniCPM predictor test](reports/minicpm-prediction.md) examine the later checkpoints. The [tail-excess protocol](reports/tail-excess-protocol.md) records a negative development result and a prospective test plan.
- **Choosing a quant:** [Retention decomposition](reports/score-retention-analysis.md) shows where lost passes and recovered misses cancel out. [Workload priorities](reports/workload-priority-choice.md) compares absolute task accuracy under illustrative weights and measured buffer budgets. The [MiniCPM5 results](reports/minicpm5-1b.md) show a sharp Q4 loss while Q5 decodes faster on the measured T4.
- **Experiment design:** [Precision planning](reports/precision-planning.md) estimates how many paired items a finer per-suite comparison would need under illustrative discordance scenarios.
- **Other measurements:** [Generation length](reports/generation-length.md) explains why higher token throughput need not shorten task completion. [Related work](reports/related-work.md) defines the scope of these experiments.
- **Separate five-suite results:** [Qwen3 1.7B](reports/qwen3-1.7b-noncoding.md) completed 1,744 outcomes across four conditions under the [noncoding protocol](reports/noncoding-cohort-protocol.md). Its [score-only archive](noncoding-scores/README.md) is separate from the 35,088 six-suite outcomes and the frozen predictors. The coding-isolation diagnostic failed closed; no coding was executed in this cohort. The [controlled Qwen3.5-2B study](reports/qwen3.5-2b-controlled-noncoding.md) completed another 2,616 five-suite outcomes, including the identical-reference replay. Neither calibration contrast nor their interaction excludes zero in its paired macro interval. [EXAONE 4.0 1.2B](reports/exaone4-1.2b-noncoding.md) adds 1,744 five-suite outcomes; Q5 retains 99.70% of its reference macro accuracy while decoding 1.73× as fast on the measured T4. All three EXAONE macro contrast intervals include zero. The three five-suite archives remain separate from the historical six-suite dataset.

Models excluded from the current comparison:

- [Phi-4 Mini Instruct](models/phi-4-mini-tool-template.md): both precision variants returned no structured calls on the five-case smoke test, even after a template compatibility fix.
- [Gemma 3 4B IT](models/gemma-tool-compatibility.md): the pinned GGUF templates do not support the native tool API used by the benchmark. No GPU ladder was run; Gemma 4 E2B IT was benchmarked instead.
- [Llama 3.2 1B Instruct](models/llama-3.2-1b-instruct.yaml): the five-case smoke test passed, but the full 16-bit reference run hit four HTTP 500 errors in the 80-case tool suite (first: `multiple_119`). The pinned llama.cpp server reported that the generated output did not match its expected PEG-native format. No complete ladder or audited score was produced.

These are compatibility exclusions, not zero task scores or quantization failures.

## Adding a model

The steps below describe the original six-suite harness. New coding evaluations require a verified isolation gate before any generated code execution; until then, stop at compatibility checks. The [five-suite protocol](reports/noncoding-cohort-protocol.md) uses separate runners without coding; do not substitute the original runner for them.

1. Add `models/<slug>.yaml`: the Hugging Face repo, the 16-bit file as `reference`, and the quant files to grade.
2. Commit and push it, then run [`kaggle/run.ipynb`](kaggle/run.ipynb) on Kaggle with `MODEL = "<slug>"` (Save Version → Save & Run All, GPU T4 ×2, internet on). Keep `SMOKE = True` to check compatibility, speed, VRAM, tool calls and all 36 long-context cases on the reference. Set it to `False` for a full six-suite ladder only after the runner uses the verified coding-isolation implementation. The five-suite study uses its own runners.
3. After an isolation-verified full six-suite run completes, download `results.zip` privately and audit it locally:

```
python -m qrc ingest results.zip
```

That first audits the complete model ladder against the frozen inputs, then unpacks the results and regenerates this README, `reports/<slug>.md` and `results/summary.csv` locally. The newer score-only publication format is separate; do not publish raw output archives.

To check an existing run without a GPU: `python -m qrc audit <slug>` (add `--full-offload` to require both VRAM contexts and the speed benchmark to fit). It checks item IDs, aggregate scores, request errors, KL chunks, build/GPU consistency and speed records. A limited smoke run never produces a results archive.

To measure speed on your own GPU instead: `python -m qrc speed <slug>` adds a column for that card.

## Repository layout

```
models/       one YAML per model
qrc/          harness: llama.cpp wrappers, task suites, report generator
data/         frozen benchmark subsets
results/      earlier response/outcome JSON and summary.csv
scores/       newer audited six-suite numeric-only outcomes and manifest
noncoding-scores/  separate five-suite score-only archives
reports/      per-model pages and research reports
kaggle/       notebook that runs the whole thing on a free T4
```

Benchmarks: HumanEval (MIT), GSM8K (MIT), BIG-Bench Hard (MIT), IFEval (Apache-2.0), BFCL (Apache-2.0), wikitext-2 (CC BY-SA). Source URLs and commits are pinned in `qrc/data.py`.

## Comparing models

Each row recommends a quantization of one model, not the best model overall. Raw scores are percentages correct on the same frozen items. Retention is quant accuracy divided by its own 16-bit reference accuracy; a weak model that retains 100% can still be worse than a stronger model that retains 95%. The CSV includes equal-weight six-suite macro accuracy and its percentage-point delta from the reference. The original recommendation table uses the mean of per-suite retention ratios; overall retention is undefined if any reference suite has zero accuracy. Newer score-only reports instead divide macro accuracy by reference macro accuracy. KLD, top-1 agreement and perplexity use the model's own tokenizer and logits and are only directly interpreted within its quant ladder. The pinned [llama-perplexity implementation](https://github.com/ggml-org/llama.cpp/blob/b13350/tools/perplexity/perplexity.cpp#L79-L107) stores baseline log probabilities in a 16-bit encoding with clipped low logits; the KL sum also [omits very low-probability terms](https://github.com/ggml-org/llama.cpp/blob/b13350/tools/perplexity/perplexity.cpp#L207-L234). The raw JSON's `ppl_ratio` uses this stored baseline, not the independently printed reference PPL. See the [Gemma example](models/gemma-tool-compatibility.md#perplexity) for a case where the distinction matters.

Long-context tiers are approximate token lengths, built from identical text at fixed character offsets; tokenizers differ. Actual prompt lengths are saved per item. Do not interpret the nominal tiers as identical token counts across families. Long-context requests now run one at a time in the shared 32k KV pool.

Historical Qwen results used two concurrent requests and did not record input hashes or a pinned model revision or scorer hashes. They remain auditable within that ladder, but are not a strict cross-model execution cohort with the serial runs. A completed serial run without input/scorer hashes (such as a run started before hash recording) remains a valid within-model report and is labeled accordingly.

Strict cross-model claims require matching frozen input hashes, the same suite/scoring revision, generation budgets, llama.cpp build, GPU type and task concurrency. Quant files should be pinned to their actual uploader revisions; different quantization recipes may share the same format name. The separate [pinned serial Qwen rerun](reports/qwen3.5-4b-serial.md) preserves the historical measurements. See [cross-model comparisons](reports/comparing-models.md) for practical choices and paired uncertainty. New results must be audited before publication; run partial tests with `--no-report`.
