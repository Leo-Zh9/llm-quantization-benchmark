# Qwen3.5-2B run provenance

- [Kaggle saved version 11](https://www.kaggle.com/code/leozh9/quantization-benchmark-llama-smoke?scriptVersionId=388802435), completed 2026-12-27.
- Archive: 1,196,398 bytes; SHA-256 `a13be9888b0126779ea290edec255c562747eefe8f0dc689cbc787820dff3a4e`.
- Pinned GGUF revision: `f6d5376be1edb4d416d56da11e5397a961aca8ae`.
- 12 variants, 6,192 item outcomes, audited with `python -m qrc audit qwen3.5-2b --full-offload`. All 96 imported files match their archive entries byte for byte.
- Same frozen six-task inputs and scorer hashes as the other pinned serial runs; llama.cpp b13350 (557d16642), Tesla T4, thinking disabled. The BF16 GGUF was converted to F16 for T4.

See the [full model report](../../reports/qwen3.5-2b.md) and [matched-size comparison](../../reports/qwen-size-comparison.md).
