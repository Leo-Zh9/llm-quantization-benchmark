# Gemma tool compatibility

The pinned Gemma 3 4B BF16 and Q4_K_M GGUFs (revision `5a3566e716d80f709ed7b79817eaf7733d2a1fce`) have identical embedded chat templates (SHA-256 `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4`) without tool definitions, calls or tool roles. Gemma 3 can follow custom function descriptions in ordinary prompts, but that is not the native API protocol used here. No GPU ladder was run.

Gemma 4 E2B IT replaced it in the benchmark. The pinned BF16 and Q4_K_M GGUFs (revision `0314792d7f1f7e229411f620751375812bb9faf2`) have a matching embedded template (SHA-256 `241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7`) with native tool support and an `enable_thinking` switch. This benchmark disables thinking and evaluates text only. The T4 preflight passed: BF16 and Q4_K_M each answered all five native-tool cases correctly, both speed runs used 99 GPU layers, and all 36 reference long-context requests completed correctly without request errors. The full four-variant ladder was audited separately.

Sources: [Gemma 3 function calling discussion](https://huggingface.co/google/gemma-3-12b-it/discussions/11), [Gemma 4 E2B model card](https://huggingface.co/google/gemma-4-E2B-it/blob/9dbdf8a839e4e9e0eb56ed80cc8886661d3817cf/README.md), [pinned GGUF files](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2).

## Memory

With [llama.cpp b13350](https://github.com/ggml-org/llama.cpp/blob/b13350/src/models/gemma4.cpp#L65-L68), the per-layer token embedding tensor is marked for lazy reads. [The graph schedules its lookup in the host buffer](https://github.com/ggml-org/llama.cpp/blob/b13350/src/models/gemma4.cpp#L190-L195). That is why GPU layer offload and GPU-resident weight size are different here. The 8k/32k CUDA allocation sums are not a process peak or total system RAM requirement. The benchmark did not measure host memory. The BF16 reference's converted weights occupy 9.28 GB on disk, but the 32k-context CUDA buffer sum is 4.56 GiB.

## Perplexity

The reference's directly measured PPL is 124.8276. The pinned llama.cpp tool [clips logits below the maximum minus 16 when caching reference log probabilities](https://github.com/ggml-org/llama.cpp/blob/b13350/tools/perplexity/perplexity.cpp#L79-L107), while the direct reference PPL uses the original true-token logit. Its quantized-run PPL ratio therefore uses a different, reconstructed baseline. All three Gemma quantized runs imply a cached baseline PPL of about 111.7234.

| Quant | Measured PPL | Tool-native PPL ratio | PPL / direct reference |
|---|---:|---:|---:|
| Q8_0 | 124.657906 | 1.115772 | 0.99864 |
| Q5_K_M | 128.430084 | 1.149536 | 1.02886 |
| Q4_K_M | 128.325256 | 1.148598 | 1.02802 |

The last column is a division of the recorded PPL values, not a replacement for the tool-native metric in the raw JSON. The KL estimate also uses the encoded reference and excludes very low-probability terms. These figures do not establish why Gemma's raw perplexity is high; token-level metrics are not directly comparable across tokenizers.
