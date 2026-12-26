# Gemma tool compatibility

The pinned Gemma 3 4B BF16 and Q4_K_M GGUFs (revision `5a3566e716d80f709ed7b79817eaf7733d2a1fce`) have identical embedded chat templates (SHA-256 `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4`) without tool definitions, calls or tool roles. Gemma 3 can follow custom function descriptions in ordinary prompts, but that is not the native API protocol used here. No GPU ladder was run.

Gemma 4 E2B IT replaces it as a candidate. The pinned BF16 and Q4_K_M GGUFs (revision `0314792d7f1f7e229411f620751375812bb9faf2`) have a matching embedded template (SHA-256 `241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7`) with native tool support and an `enable_thinking` switch. This benchmark disables thinking and evaluates text only. Native tool response parsing, memory fit and all 36 reference long-context requests must pass the same preflight; metadata alone does not establish that they work on the pinned llama.cpp build.

Sources: [Gemma 3 function calling discussion](https://huggingface.co/google/gemma-3-12b-it/discussions/11), [Gemma 4 E2B model card](https://huggingface.co/google/gemma-4-E2B-it/blob/9dbdf8a839e4e9e0eb56ed80cc8886661d3817cf/README.md), [pinned GGUF files](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2).
