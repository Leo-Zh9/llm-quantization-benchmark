# Prospective family metadata

The [frozen tail-excess protocol](../reports/tail-excess-protocol.md) fixes the eligible order: EXAONE 4.0 1.2B, then Nemotron 3 Nano 4B. These configurations establish metadata only. No new accuracy outcomes have been examined, and no runtime result is claimed.

The four GGUFs in each ladder were inspected using HTTP 206 byte ranges of at most 16 MiB per file. Tensor names, shapes and embedded template hashes agree across the four files in each family. Header-derived packed lengths agree with each file's declared byte size. The table lists file sizes and the publisher's LFS SHA-256 metadata; the full remote tensor payloads were not downloaded or independently hashed.

| Condition | EXAONE bytes | Nemotron bytes |
| --- | ---: | ---: |
| BF16 | 2,563,248,416 | 7,957,647,392 |
| Q8_0 | 1,363,939,616 | 4,233,679,008 |
| Q5_K_M | 929,616,160 | 3,159,586,464 |
| Q4_K_M | 812,437,792 | 2,900,295,712 |

| Condition | EXAONE LFS SHA-256 | Nemotron LFS SHA-256 |
| --- | --- | --- |
| BF16 | `a8fb80177b4d16ac77d3ceb8fd4831058358ad4aee6fadc800e24797eef78b88` | `d830bc715fe0f307c8cc70f2e28b60541ce7533bb84b68306148439230c13cf2` |
| Q8_0 | `cc0b2a3f447e134cafd2853104d06227122cc280f4c9fee8c90172066174ef04` | `81d4c5931c42f34789267445139dbdb196073760b99e11fbc7067fa2d2d7d629` |
| Q5_K_M | `8a7e39590e2686d990e6597f8dc95781aa084eb280c36ddd46d88dd759404972` | `6632af17955edf5b33fbe4a3aaa8764bd0fd867b9c4ff666fbe5eaf6713e6d4c` |
| Q4_K_M | `7b5e753540183ae4d56e6febd9b48cdd944de53386e6faa8f51c8f98cb2b47df` | `e515c9ceb10ae503db22a201fade92167f757510d1247a65987f8b6ae9e296e7` |

EXAONE is the [official LG GGUF ladder](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF/tree/162446400ea4596377a3ce1d3ddffa32971af0a6), released [July 15, 2025](https://www.lgresearch.ai/blog/view?seq=576). It uses the noncommercial EXAONE 1.2 license. The embedded tool template SHA-256 is `de64119ec8394ec3619221283a05fc8019c9a319cbdf2a471fe1ee8c36119616`. The original server instructions used an external template to accommodate an older runtime; b13350 supports the embedded template's `tojson(ensure_ascii=False)` argument. The fixed non-thinking configuration uses the embedded template and must pass native structured-call preflight instead of replacing it after inspecting scores.

Nemotron is the [pinned Unsloth ladder](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF/tree/8e81be55c5aa3d63bb82b6ceec62d50805d9e1bb), based on the [NVIDIA March 16, 2026 model release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/b1ac4a3f7049cc760ad2e893d95f63174b4af89e/README.md). The weights use the NVIDIA Nemotron Open Model License. The embedded tool template SHA-256 is `967c7e2c1359ebf76387b757d440fcb3c812530139fd1428596b7f34c75f5bc0`, matching the specialized XML tool-call handler in [b13350](https://github.com/ggml-org/llama.cpp/blob/b13350/common/chat.cpp). Its quantized headers name a calibration importance matrix; the actual calibration bytes and complete recipe are not independently verified.

The metadata inspection of Nemotron Q4_K_M and Q5_K_M required GGML types 6 (Q5_0, 32 values per 22-byte block) and 7 (Q5_1, 32 values per 24-byte block), verified against the pinned [GGML type IDs](https://github.com/ggml-org/llama.cpp/blob/b13350/ggml/include/ggml.h) and [block definitions](https://github.com/ggml-org/llama.cpp/blob/b13350/ggml/src/ggml-common.h). The repository's existing header summarizer does not yet recognize these types. An in-memory inspection extension was used only to verify their descriptors and byte counts; the shipped analyzer and benchmark runner remain unchanged. Its Q4_K_M and Q5_K_M packed rates are 5.82331 and 6.34535 bits per parameter, respectively. EXAONE's corresponding rates are 5.05384 and 5.78655. These are different artifact recipes, not a fixed-bitwidth causal comparison.

Both candidates still require the same T4/b13350 compatibility gate, with full placement, native structured tool calls and serial long-context completion. No model weights or responses are included here.
