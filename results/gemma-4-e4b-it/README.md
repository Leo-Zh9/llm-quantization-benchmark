# Gemma 4 E4B IT run provenance

- [Kaggle saved version 13](https://www.kaggle.com/code/leozh9/quantization-benchmark-llama-smoke?scriptVersionId=388847590), completed 2026-12-27.
- Archive: 471,699 bytes; SHA-256 `a90d2edebce4ce508fa77c17bc926bbf6f095aa384dccffe4dafc5daf9ce8096`.
- Pinned GGUF revision: `bfc15c382204943c3a8fff0c750b94ae2364d7a3`.
- Four variants, 2,064 item outcomes, audited with `python -m qrc audit gemma-4-e4b-it --full-offload`. All 32 imported raw files match their archive entries byte for byte.
- Same frozen inputs, scorer hashes and serial long-context settings; llama.cpp b13350 (557d16642), Tesla T4, thinking disabled. BF16 was converted to F16.

The uploader's [model family](https://huggingface.co/google/gemma-4-E4B-it) uses per-layer embeddings; CUDA buffers do not include all host memory. This run measures text-only inference, not the vision or audio projectors.

See [the model report](../../reports/gemma-4-e4b-it.md) and [matched-size comparison](../../reports/gemma-size-comparison.md).
