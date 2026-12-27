# Controlled quantization recipes

The [Qwen size comparison](qwen-size-comparison.md) compares downloadable artifacts, not a controlled quantization experiment. Q4_K_M has more packed bits per parameter than IQ4_XS on both checkpoints, but wins on 4B and loses on 2B. The [tensor layouts](qwen-tensor-layouts.md) show differing allocations; the original calibration data and quantizer settings are not fully known.

## Experiment

Start with Qwen3.5-2B, using the exact BF16 GGUF from the existing ladder and its F16 conversion as the common reference. Repeat on Qwen3.5-4B only after the 2B pipeline is verified. Both source revisions are already pinned in the model YAMLs. Generate a new importance matrix for each checkpoint from the same calibration text; do not reuse the uploader's matrices.

| Condition | Tensor type assignment | Calibration |
|---|---|---|
| K-none | The observed Q4_K_M artifact layout | None |
| K-cal | Same as K-none | Fixed train split |
| IQ-none | The observed IQ4_XS artifact layout | None |
| IQ-cal | Same as IQ-none | Fixed train split |

Use the same F16 input bytes for all quantizations and inference on the reference. The b13350 quantizer accepts explicit name-to-type assignments through a tensor type file. Use exact escaped, anchored names from the existing GGUF descriptors, not the default mixed-format policy: that policy can itself change assignments when an importance matrix is supplied. Both IQ4_XS and the K types in these two layouts are optional-matrix formats in the pinned quantizer source. Verify the produced headers before grading; reject the comparison if tensor names, shapes or types differ within a calibration pair. The actual quantized bytes should differ, but the packed tensor sizes must agree.

The calibration corpus is the train member of the pinned [WikiText-2 archive](https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip): `wikitext-2-raw/wiki.train.raw`, 10,940,747 bytes, SHA-256 `6707892fa3788b5ab9ed78ab5ff37d9fe825f6011a2ad4fcd6a6d467f0e7da57` (verified). The benchmark uses the separately hashed test member. Process the first 128 chunks at 512 tokens each (65,536 nominal tokens), no benchmark questions or generated responses. Record the actual token/chunk count. This keeps deliberate calibration and evaluation input selection separate; it is not a guarantee that web-derived text never overlaps.

Build and run the two tools from [b13350](https://github.com/ggml-org/llama.cpp/tree/b13350), with the exact build already used for inference. Command shapes, pending execution preflight:

```sh
llama-imatrix -m reference-f16.gguf -f wiki.train.raw -o calibration.gguf \
  -c 512 -b 512 --chunks 128 -ngl 99

llama-quantize --tensor-type-file k-layout.txt reference-f16.gguf k-none.gguf Q4_K_M
llama-quantize --imatrix calibration.gguf --tensor-type-file k-layout.txt \
  reference-f16.gguf k-cal.gguf Q4_K_M
llama-quantize --tensor-type-file iq-layout.txt reference-f16.gguf iq-none.gguf IQ4_XS
llama-quantize --imatrix calibration.gguf --tensor-type-file iq-layout.txt \
  reference-f16.gguf iq-cal.gguf IQ4_XS
```

Check the exact CLI and logs against the pinned [quantizer](https://github.com/ggml-org/llama.cpp/blob/b13350/src/llama-quant.cpp) and [importance matrix tool](https://github.com/ggml-org/llama.cpp/blob/b13350/tools/imatrix/README.md). These commands are a plan, not verified runnable recipes. The current public-artifact runner assumes a Hub file per variant, so the local-generation path needs explicit provenance and cache validation before a full run. Do not change that assumption for the existing ladders.

## Measurements and stopping rules

1. Save source and derived GGUF SHA-256 values, the complete tensor type files, compiler/build revision, calibration corpus/matrix hashes, commands, thread counts, warnings and actual layout/byte counts. Verify the new reference's native tool and long-context preflight. If quantization fails or silently substitutes a type, stop before the full ladder.
2. Run the existing six frozen suites (516 items per condition), with the same serial long-context protocol, greedy requests and scoring. Include the fresh reference and one separately restarted reference repeat on the same GPU. Record pass/fail agreement and task errors; a repeat that changes outcomes is evidence about execution variability, not quantization. Compare VRAM and inference speed using the existing settings too.
3. The primary contrast is calibrated minus uncalibrated net macro accuracy for each fixed layout, then the difference between those contrasts. Also report lost reference passes, gained passes, per-suite scores and paired item-bootstrap intervals, with the same resampling indices across conditions. Report all conditions regardless of direction. If the observed reversal remains after common calibration, it supports a recipe/checkpoint interaction; if it disappears, the original artifact comparison alone was insufficient. Neither outcome identifies a causal model-size effect.

This is a four-condition experiment plus reference and repeat, not another twelve-format ladder. The uncalibrated and calibrated pairs hold nominal format and allocation constant; the two layouts do not have equal bit rates and are not a controlled comparison of the quantization algorithm alone. Address equal-budget tensor allocation separately, after the result, rather than choosing new types based on these scores. Keep all results under a new cohort identifier and never substitute them for the downloadable-artifact tables. No GPU result is claimed yet.
