# The same quant label does not imply the same bit allocation

The [matched-size Qwen comparison](qwen-size-comparison.md) found a reversal: IQ4_XS outscored Q4_K_M for 2B, but not for 4B. To investigate, inspect the tensor descriptors of the exact four GGUF artifacts used in those runs, rather than treating every weight as four bits.

## Measured layouts

The GGUF headers are read from the first 16 MiB of each pinned Hugging Face file using HTTP byte ranges (206). Tensor shapes and quantization types determine the total parameter count and packed bytes using [llama.cpp b13350's type/block sizes](https://github.com/ggml-org/llama.cpp/blob/b13350/gguf-py/gguf/constants.py). All reconstructed tensor extents end at the declared file size; no model weights are needed for the calculation.

Percent of tensor elements stored in each type, with actual bits per parameter calculated from packed tensor data (includes block overhead, excludes header and padding):

| Checkpoint / quant | Q4_K | IQ4_XS | Q5_K | Q6_K | Q8_0 + F32 | Bits/parameter | Macro % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2B Q4_K_M | 48.59% | 0% | 16.05% | 35.27% | 0.09% | 5.3985 | 69.72 |
| 2B IQ4_XS | 0% | 68.54% | 4.35% | 27.02% | 0.09% | 4.9400 | 74.17 |
| 4B Q4_K_M | 57.53% | 0% | 17.95% | 24.40% | 0.12% | 5.1928 | 92.22 |
| 4B IQ4_XS | 0% | 78.29% | 6.48% | 15.11% | 0.12% | 4.6909 | 90.42 |

Both 2B files contain 320 tensors (1,881,825,088 elements), both 4B files 426 (4,205,751,296 elements); within each checkpoint all names and shapes match. The token embedding tensor remains Q6_K across both formats, but it accounts for 27.02% of the 2B model and 15.11% of 4B. Q4_K_M stores half of the feed-forward down-projection elements in Q6_K; IQ4_XS stores all of them in IQ4_XS. The attention QKV projection goes from Q5_K to IQ4_XS. The importance-matrix metadata names the same calibration file within each checkpoint, but different files across sizes; file names alone do not prove recipe equivalence.

Despite the higher effective bit rate, 2B Q4_K_M scores 4.45 macro points below 2B IQ4_XS. The 4B checkpoint shows the opposite ordering. Average bits alone do not explain the observed results. This is evidence of a checkpoint/format interaction, not a causal identification of which tensors account for it.

A controlled later study can vary tensor assignments on one fixed reference checkpoint and calibration corpus. That changes the experiment from comparing actual distributed artifacts to isolating the recipe; keep the two comparisons separate.

## Reproduce

```sh
python -m qrc.gguf_metadata qwen3.5-2b Q4_K_M
python -m qrc.gguf_metadata qwen3.5-2b IQ4_XS
python -m qrc.gguf_metadata qwen3.5-4b-serial Q4_K_M
python -m qrc.gguf_metadata qwen3.5-4b-serial IQ4_XS
```

Add `--tensors` for the individual names, type codes (shown as type names), shapes and offsets. The reader rejects unrecognized block types, truncated metadata and inconsistent file sizes. It does not evaluate weights or verify an entire artifact checksum.
