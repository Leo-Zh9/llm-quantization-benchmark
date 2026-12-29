# Five-suite score-only outcomes

The [Qwen3 1.7B run](../reports/qwen3-1.7b-noncoding.md) completed all 436 items per condition (four conditions, 1,744 outcomes). This is a separate cohort: coding was excluded before running. It is not part of the six-suite [score dataset](../scores/README.md) or the frozen predictors.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| [qwen3-1.7b-noncoding-v1-scores.zip](qwen3-1.7b-noncoding-v1-scores.zip) | 21,036 | `48c696f5cbb2b21b6f4fbd5f924dd72e079999fb40f5e2f3db8710aff036f92b` |

This is the original canonical score-only archive from Kaggle saved version 2, not a regenerated ZIP. Its five members are `summary.json` and `0.csv` through `3.csv` (BF16-derived F16, Q8_0, Q5_K_M and Q4_K_M in that order). Each CSV contains 436 rows of `suite_id,item_index,ok`. Suite IDs retain the original ordinals 1–5, item indices are zero-based within each frozen suite and scores are 0 or 1. The summary contains source/protocol, artifact and measurement pins, paired counts and bootstrap intervals.

To verify the archive and recompute its score-based analysis against the exact expected execution source, from the repository root:

```python
from pathlib import Path
from qrc.noncoding_scores import QWEN, verify_archive

summary = verify_archive(
    Path("noncoding-scores/qwen3-1.7b-noncoding-v1-scores.zip").read_bytes(),
    QWEN,
    "336d8432b351bf72d9f66421239345f94e17347e",
    "d7d08f83557a0edd6b6161ec7d78a671a8ce27b2",
)
print(summary["analysis"])
```

The verifier checks the exact member and schema allowlists, SHA-256 receipts, canonical encoding, CRC, fixed item ordering and paired statistics. The raw answers were regraded privately by the runner; readers cannot independently regrade them or authenticate GPU measurements from these score-only bytes. No raw responses, generated tool arguments, logs or private paths are included. See the [frozen protocol](../reports/noncoding-cohort-protocol.md) and [archive contract](../reports/noncoding-score-archive.md).
