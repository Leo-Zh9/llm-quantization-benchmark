# Five-suite noncoding cohort: controlled recipes and Qwen3 1.7B

**Protocol, not results.** The coding-isolation compatibility gate failed closed before any generated Python execution, model download or inference. The aggregate diagnostic does not identify the failed kernel or fixture check. The six-suite coding-isolated studies remain unrun. Do not rerun that diagnostic blindly, remove its restrictions, score generated Python without isolation, or treat this design as evidence that the coding gate would pass on a GPU image.

The following narrower research question can be answered without executing model output: how does quantization change math, reasoning, retrieval, native structured tool-call matching and instruction following under otherwise fixed conditions? This is a separate, preregistered five-suite evaluation, not a repaired six-suite benchmark or a replacement for its coding capability. No prompts, model selection, tensor layouts or scoring rules are selected according to these new outcomes.

## Frozen inputs and execution

Evaluate exactly these original task IDs, in their original order within each suite:

| Original suite ordinal | Suite | Items |
| ---: | --- | ---: |
| 1 | math | 120 |
| 2 | reasoning | 120 |
| 3 | longctx | 36 |
| 4 | tools | 80 |
| 5 | instruct | 80 |
| | Total per condition | 436 |

Ordinal 0 (coding, 80 items) is excluded and is neither requested nor graded. It is not a zero score, missing request, imputed result, optional runtime fallback or denominator adjustment after seeing outputs. The five-suite macro is the mean of five suite accuracies, and item-weighted totals use 436. Do not label either as the historical six-suite macro.

Use exact frozen data files, Wikitext test corpus and original request/score functions in qrc/suites.py, qrc/ifeval.py and qrc/client.py from reviewed public source tree fa70067426fc9b7503face905c4c637cc32837f2 (commit e7bbb36897519ffda12c7dbdd7bd2e648239a488). Preserve existing data fingerprints and scorer hashes, including static coding data hash only as a provenance record, not a loaded task. Record separate included/excluded suite lists and executed counts. Keep current public six-suite runner and qrc.scores compiler unchanged; a separate runner must use an immutable allowlist of the five named request/score functions, require exact suite order/IDs/counts and accept no generic suite-selection flag. No code path from this runner invokes coding request, scorer, HumanEval download, subprocess grading, or dynamic execution of model text. Test this with a fail-on-call coding sentinel and generated tool-call text resembling shell/Python/network actions that can be parsed and scored but cannot execute.

Use b13350 (557d16642), verified Tesla T4 physical GPU 0 bound by UUID, fresh artifacts, 32,768-token task context, four slots, greedy requests (temperature 0, top_k 1, seed 0), serialized long-context requests (one worker; other suites four), native tool schemas and existing model-specific non-thinking templates. Preserve each cohort's full-placement policy, evidence and fit flags below. No request cap, replacement IDs, new templates, fallback parser, failed-item retries or benchmark tuning. Require actual load marker before first task on each fresh server. Missing/ambiguous placement, protocol/hash mismatch, request/scorer error, reference native-tool failure, missing/duplicate/reordered rows, wrong GPU or incomplete role stops entire cohort. Keep same time/VRAM probes and measurement settings; distinguish recorded buffer sizes from general VRAM peaks and requested llama-bench placement from observed per-layer placement.

## A. Controlled Qwen3.5-2B calibration (qwen3.5-2b-controlled-noncoding-v1)

Follow existing [generation plan](controlled-recipe-plan.md) and [controlled-quality design](controlled-quality-protocol.md), except task allowlist and explicit score-only output contract below. Compatibility archive is a diagnostic prerequisite only, independently audited, SHA256 d3e2281793c06cafcefc5b4b7bc0096dcfd9fd749ace0fc7717a7c3d17cdd90a (417677 bytes); never reuse its outcomes, weights, matrix or caches.

Use exact pinned source revision f6d5376be1edb4d416d56da11e5397a961aca8ae, common F16 reference, K/IQ tensor layouts, same BF16 source-derived weights, same calibration training corpus, 128 chunks of 512 positions, and four threads. Generate fresh F16 and all four layouts on the single T4, verify artifact/recipe and tensor assignments against compatibility provenance, record new calibration-matrix digest without expecting identical fresh GPU bytes. Keep explicit full-offload settings and require model block count plus output layer at every task startup for every condition/repeat. Reverify model hashes, GPU and binary evidence during run.

Fixed server/condition order:

1. F16 reference
2. K-none
3. K-cal
4. IQ-none
5. IQ-cal
6. F16 reference-repeat, identical reference bytes and new server

Each runs 436 items in the same order and settings. Five conditions = 2,180 outcomes; repeated reference = 436 outcomes; total = 2,616 new requests. Do not use compatibility scores to replace a role/suite. Both F16 runs must record >0 native structured tool calls and >0 correct tool calls; quantized roles record native counts, including a genuine zero if observed, without dropping a role for poor quality. No KL changes or measurements introduced; perform the existing 8,192/32,768 context VRAM and throughput probes on five conditions, not repeat.

Primary paired contrasts, percentage points within each suite then equal-weighted average across five suites:

- K-cal minus K-none.
- IQ-cal minus IQ-none.
- Interaction: (IQ-cal minus IQ-none) minus (K-cal minus K-none).

Report reference-replay minus reference separately, and lost reference passes, gained passes, discordance, accuracy and absolute counts per suite/condition. Use 2,000 paired suite-stratified bootstrap draws, seed 1234, same sampled item indices across conditions/contrasts, percentile 95% intervals (lower/upper indexed bounds). No model/role resampling, significance hunting, or multiplicity-adjusted claim. Fixed order and one GPU/session mean reference repeat measures limited within-session drift, not inter-device replication. Report bit rates and calibration/layout provenance, avoid causal architecture claims, and caution differences may be smaller than replay variation. One checkpoint, fixed tasks and unequal packed layout bit rates limit interpretation.

## B. Qwen3 1.7B artifact ladder (qwen3-1.7b-noncoding-v1)

Follow pinned publisher artifacts and exact environment from [the Qwen3 protocol](qwen3-1.7b-private-protocol.md), with same explicit exclusion and score-only export. Compatibility v26 log (366 requests, aggregate evidence only; SHA256 0bf70947907f30c617fac59eda64230b91f530c007f4344ba7066f8d9381d9b5, 17530 bytes) is prerequisite, not input to any score.

Fresh publisher files from unsloth/Qwen3-1.7B-GGUF@d7f544eead698dbd1f15126ef60b45a1e1933222, LFS size/digest pins in reviewed qrc/qwen17_private.py, exact verified BF16-to-F16 reference derivation, fixed order BF16-derived F16, Q8_0, Q5_K_M, Q4_K_M. Require original fit-enabled task startup with log verbosity and actual 29/29 layer evidence before every task server; separate full-placement VRAM probes, ngl=99 throughput request, unchanged 40 Wikitext KL chunks with artifact and reference-logit digests. Public fit-enabled KL routine is not independently attested full-placement for every call. Each role = 436 tasks; total = 1,744 new outcomes. Do not reuse v26 requests or results. Preserve prior native compatibility gate: each role >0 native structured calls and reference >0 correct calls; that is a compatibility exclusion, not a minimum quantized accuracy requirement. Report native structure separately from correctness.

Report absolute accuracy and five-suite retention separately, lost/gained reference passes, discordant items, macro delta, per-suite delta and paired intervals (same 2,000 draws, seed 1234 for all roles), performance and KL metrics with existing caveats. No repeat added to this artifact ladder, so drift not independently measured here. Qwen3 is cross-generation within one family, not an independent-family or prospectively untouched predictor-test checkpoint. Existing six-suite predictors/holdout evaluation stay frozen and receive no five-suite macro values, features fitted to new outcomes, or substituted coding results.

## Score-only evidence and publication

Raw responses and tool arguments are transient private evaluation data only, under a fresh mode-0700 workspace in /tmp, the fixed deadline and a no-credential process environment. Raw outcomes, model files, generated weights, server logs and intermediate measurements never enter /kaggle/working, even on failure. No tool calls execute: existing client decodes JSON, tool scorer matches names and argument structures only. Other allowed scorers inspect strings and compare against frozen values, without executing them. New runner must not call six-suite graded runner with defaults, global coding-scorer monkeypatches or fallback paths. Suppress nonaggregated task/server stderr and exception bodies; coarse error class/fixed stage names only. Old coding-isolation gate stays mandatory for any future coding evaluation.

Before creating any downloadable output:

1. Verify frozen source tree, exact task/role order, all included IDs/counts, complete boolean values, no request/scorer error markers, artifact/model/binary/GPU/placement provenance and required native-tool compatibility. Verify raw outcome digests privately.
2. For every included row, re-score same response using unchanged fixed suite scorer and original item; compare re-score with recorded boolean and reject discrepancies. No request is replayed or output executed. Native JSON counts must be calculated from original structured responses using pinned definition, not inferred from correctness; distinguish native call structure from correct selection.
3. Build separate fixed five-suite scores-only schema, not existing six-suite CSVs or aggregate summary. Each role has exact 436-row CSV of original numeric suite ordinal (1–5), zero-based original within-suite ordinal and 0/1 outcome. Preserve fixed order, role identity, matrix shape, no duplicates. Do not include raw task ID text or response-derived strings; ordinal mapping reproducible from pinned source. Record only fixed cohort/role IDs, pinned identifiers/hashes with strict shapes, numeric counts, accuracy/contrasts/intervals/native-JSON count/speed/VRAM/KL, and enumerated placement status, protocol, hardware/build and exclusion reasons. Validate finite bounds, exact keys, role/file allowlist, source pin and derivative hashes; recompute aggregate metrics from CSV independently. No freeform content, prompts, tool names/arguments, raw responses, logs, cache paths, user home paths, credentials, arbitrary generation manifests or model/binary files in downloadable artifact.
4. Build the score-only derivative and archive in separate private scratch under /tmp, not the output directory. Check the exact member whitelist, no duplicate names/unsafe paths, size bounds, CRC, all aggregate/CSV recomputations and SHA-256. Only after this succeeds, copy the already verified **scores-only archive bytes** to an exclusive, fresh mode-0600 temporary file inside /kaggle/working. The private notebook may capture this directory after a crash; therefore the temporary file must contain only the validated safe derivative (fixed numeric/boolean/hash/enumerated fields), never raw outputs, arbitrary manifest text, paths or logs. Check staged file length/hash and rerun the complete score-only validator, fsync the staged file, and atomically rename within the same directory to a fresh final archive name, rejecting existing paths or symlinks. Fsync the output directory; remove temporary and incomplete output on failure. A crash may leave temporary score-only bytes, which are not a completed archive and must not be reported, downloaded for publication or used as results. Only the exact final archive name with successful completion and revalidation is eligible for retrieval. No outside-directory same-filesystem staging assumption or cross-filesystem rename fallback. Clean both private scratch and staged files on success/failure. An independent reviewer can reproduce score-based analysis from the derivative and inspect the pinned verifier, but cannot independently re-score raw responses from the exported package; describe limitation rather than claiming external raw regrading. Release remains separate explicit audited decision; no automatic public ingestion.

Exact whitelist: fixed summary.json plus six condition CSVs for controlled (2,616 rows), or four CSVs for Qwen3 (1,744 rows), nothing else. Per-cohort summary must state schema version, no coding execution, five-suite denominator and explicit exclusion before outcomes, native tool count semantics, within-run conditioning, aggregate verification status and exact public source revision. Separate bounded numeric/pinned-hash provenance for controlled generated artifacts/calibration and Qwen3 pinned publisher/conversion/reference-logits verification. Verify GPU UUID and physical device privately; derivative may identify T4, memory, driver, and same-device verification, not private raw UUID or filesystem path. No raw response file survives into output artifact. Delete temporary workspace on success/failure; never copy raw outcomes/generated text to persistent output directories.

Retain reviewed absolute wall limits (controlled generation 105 minutes, controlled outer 240/internal at most 225; Qwen3 outer 180/internal at most 165) until bounded profiling justifies a separately recorded, prospectively fixed shorter cap. Stop rather than start if free GPU quota cannot cover cap. Actual CPU gate failed, so do not schedule another coding-isolated GPU/CPU run without new authorized evidence and explicit isolated runtime verification. Reduced suite count does not establish lower turnaround time. No fallback to incomplete result.

## Interpretation

The narrower study may omit precisely the capability most sensitive to quantization. It gives new within-run evidence for five included workloads, not evidence about coding degradation, full six-suite quality, production agent reliability, benchmark contamination, arbitrary model families, or model authorship. Do not combine its macro values with earlier six-suite tables, frozen predictor training/evaluation, or cross-cohort retention headlines. Historical subset comparison, if ever planned, must be separate, clearly labeled analysis using same five tasks, denominator and compatible execution provenance; none is part of this preregistration. Six-suite studies can proceed only after a safe coding environment passes mandatory kernel and trusted-fixture gate. The five-suite design has no result until exact implementation, independent review and complete verified run.
