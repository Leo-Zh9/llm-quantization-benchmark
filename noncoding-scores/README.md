# Five-suite score-only outcomes

The [Qwen3 1.7B run](../reports/qwen3-1.7b-noncoding.md) completed all 436 items per condition (four conditions, 1,744 outcomes). The [controlled Qwen3.5-2B run](../reports/qwen3.5-2b-controlled-noncoding.md) completed 2,616 outcomes across six servers, including the 436-item reference replay. The [EXAONE 4.0 1.2B run](../reports/exaone4-1.2b-noncoding.md) completed 1,744 outcomes across four conditions. The [Nemotron 3 Nano 4B run](../reports/nemotron-3-nano-4b-noncoding.md) completed 1,744 outcomes across four conditions. The [K2-Horizon 0.9B run](../reports/k2-horizon-0.9b-noncoding.md) completed 1,744 outcomes across four conditions. These are separate cohorts: coding was excluded before running. None is part of the six-suite [score dataset](../scores/README.md) or the frozen predictors.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| [qwen3-1.7b-noncoding-v1-scores.zip](qwen3-1.7b-noncoding-v1-scores.zip) | 21,036 | `48c696f5cbb2b21b6f4fbd5f924dd72e079999fb40f5e2f3db8710aff036f92b` |
| [qwen3.5-2b-controlled-noncoding-v1-scores.zip](qwen3.5-2b-controlled-noncoding-v1-scores.zip) | 30,325 | `fefb0d0d6153b1ce8a70c5d1951485e6cd3c55b3d2ada03079193d824aaeaa56` |
| [exaone4-1.2b-noncoding-v1-scores.zip](exaone4-1.2b-noncoding-v1-scores.zip) | 20,486 | `6d57bdd774e729972604aeb32575e7440405ec723a4d797eaa1b8c3c2542c08b` |
| [nemotron-3-nano-4b-noncoding-v1-scores.zip](nemotron-3-nano-4b-noncoding-v1-scores.zip) | 20,504 | `27f84f067b9757de3c5466539c6d424cb00733d7658a70c85a0c79db996093b4` |
| [k2-horizon-0.9b-noncoding-v1-scores.zip](k2-horizon-0.9b-noncoding-v1-scores.zip) | 20,525 | `82555e21082c001219c32c111e48f29ed30aa94d99cf25da9bc79c71f017e969` |

The K2 archive is also an original canonical score-only archive, from Kaggle saved version 1. The other four are original canonical score-only archives, not regenerated ZIPs. The two Qwen runs used Kaggle saved version 2; EXAONE and Nemotron used version 1. The Qwen3 1.7B, EXAONE, Nemotron and K2 archives each have five members: `summary.json` and `0.csv` through `3.csv` (BF16-derived F16, Q8_0, Q5_K_M and Q4_K_M in that order). The controlled archive has seven members: `summary.json` and `0.csv` through `5.csv` (F16, K-none, K-cal, IQ-none, IQ-cal, F16 repeat in order). Each CSV contains 436 rows of `suite_id,item_index,ok`. Suite IDs retain the original ordinals 1–5, item indices are zero-based within each frozen suite and scores are 0 or 1. The summary contains source/protocol, artifact and measurement pins, paired counts and bootstrap intervals.

To verify the archive and recompute its score-based analysis against the exact expected execution source, from the repository root:

```python
from pathlib import Path
from qrc.noncoding_scores import CONTROLLED, EXAONE, NEMOTRON, QWEN, verify_archive

summary = verify_archive(
    Path("noncoding-scores/qwen3-1.7b-noncoding-v1-scores.zip").read_bytes(),
    QWEN,
    "336d8432b351bf72d9f66421239345f94e17347e",
    "d7d08f83557a0edd6b6161ec7d78a671a8ce27b2",
)
print(summary["analysis"])
controlled = verify_archive(
    Path("noncoding-scores/qwen3.5-2b-controlled-noncoding-v1-scores.zip").read_bytes(),
    CONTROLLED,
    "336d8432b351bf72d9f66421239345f94e17347e",
    "d7d08f83557a0edd6b6161ec7d78a671a8ce27b2",
)
print(controlled["analysis"])
exaone = verify_archive(
    Path("noncoding-scores/exaone4-1.2b-noncoding-v1-scores.zip").read_bytes(),
    EXAONE,
    "23ad8da17761f7accf2a0aefb0f8b8cff65ff22d",
    "145f539398cbf33714dd75cd6404e7d5553d7fbb",
)
print(exaone["analysis"])
nemotron = verify_archive(
    Path("noncoding-scores/nemotron-3-nano-4b-noncoding-v1-scores.zip").read_bytes(),
    NEMOTRON,
    "a761b5ccc799e2e618107d42b6508c9b5a472101",
    "8e1e888be769ecb29070f24ce72f8f653fd80a98",
)
print(nemotron["analysis"])
```

The verifier checks the exact member and schema allowlists, SHA-256 receipts, canonical encoding, CRC, fixed item ordering and paired statistics. The raw answers were regraded privately by the runner; readers cannot independently regrade them or authenticate GPU measurements from these score-only bytes. No raw responses, generated tool arguments, logs or private paths are included. See the [frozen protocol](../reports/noncoding-cohort-protocol.md) and [archive contract](../reports/noncoding-score-archive.md).

To verify K2 against its execution source:

```python
from pathlib import Path
from qrc.noncoding_scores import K2, verify_archive

k2 = verify_archive(
    Path("noncoding-scores/k2-horizon-0.9b-noncoding-v1-scores.zip").read_bytes(),
    K2,
    "a6737cd3feae08f00ac91b2de232ddd4ef5de831",
    "6008a5de1e0af6db662f15171174f4f392238c36",
)
print(k2["analysis"])
```
