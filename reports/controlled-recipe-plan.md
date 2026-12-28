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

## Generation preflight (implementation, not a run)

`qrc.controlled_recipe` implements the four generation commands for 2B only. It deliberately does not import the grading runner or write to `results/`. It refuses an existing destination rather than trusting partial or stale caches, checks the pinned Hub commit and LFS SHA-256 against the complete BF16 source, compares both observed descriptor layouts to that source, and checks the F16 conversion. Both calibrated outputs must record the same matrix, exact train member and 128 chunks. The quantized tensor hashes must differ from their uncalibrated counterparts, while nonquantized tensor bytes must stay unchanged; file hashes alone could differ merely because of metadata. The manifest records the changed tensor names and counts per type, source/output hashes, tool binary hashes, actual build evidence, physical GPU UUID and PCI identity, thread count, complete commands, logs, tensor descriptors and assignment files. All tools must resolve to a single build directory. The server and imatrix tool report their version before work starts; b13350 quantize has no version flag, so its actual build line must match on the F16 conversion and every quantization.

The 65,536 token positions are nominal. The announced chunk count alone is insufficient: the matrix's saved metadata and final save log must independently agree with 128 chunks at 512 positions and the exact train path. This evidence establishes the recorded collection extent, not universal activation coverage. Partial/missing-data warnings from collection or quantization stop the experiment with status `partial_calibration`. The pinned quantizer excludes embeddings and output weights from its missing-data warning, so the absence of a warning does not establish coverage of every tensor. Other failed checks retain diagnostics and leave status `failed`. Even `headers_verified` never enables grading by itself.

On a scratch filesystem with at least 18 GiB available, use the original b13350 CUDA build, including `llama-imatrix`. If compiling from source, add `llama-imatrix` to the existing notebook's build targets. Use one GPU:

```sh
CUDA_VISIBLE_DEVICES=0 QRC_LLAMA_DIR=/path/to/b13350/bin \
  timeout --signal=TERM --kill-after=30s 110m \
  python -m qrc.controlled_recipe /kaggle/temp/qwen2b-recipe-v1 --generate --budget-minutes 105
```

The notebook should stop on any failure and preserve only the manifest, logs and assignment/descriptor files for inspection, not model weights. Do not call `qrc all` with the public-artifact YAML: the local-generation cohort needs a separate runner adapter that validates the materialized file hashes, followed by the fresh reference tool/long-context smoke test and a separately restarted reference repeat. This preflight is covered by synthetic metadata, checksum, chunk-log and payload-hash tests, but the actual quantizer and matrix commands must still be verified on the pinned build before starting full evaluations. The command has a 105-minute internal budget (90–110 selectable) and a 110-minute external wall-clock timeout, including downloads, hashing and subprocess startup. Cap the whole GPU session at 120 minutes, including binary setup; shorten the command timeout if setup consumes more than 10 minutes. If a source build would leave less than 90 minutes, stop before generation rather than starting an undersized run. Review remaining quota before any submission. The physical GPU at nvidia-smi index 0 is selected by UUID for all subprocesses to avoid CUDA/NVML indexing ambiguities.
