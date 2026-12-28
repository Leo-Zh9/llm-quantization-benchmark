# Score-only outcomes

This release covers five additional audited checkpoints: Qwen3.5 0.8B (12 variants), Granite 4.0 H Micro (4), LFM2.5 1.2B Instruct (4), Granite 4.0 H 1B (4), and MiniCPM5 1B (4). Each variant completed all 516 frozen items; 14,448 outcomes total. Earlier full-response releases under `results/` are unchanged.

## Format

`manifest.json` contains the schema version, public model/variant mapping, pinned model revisions, original private archive fingerprints, dataset/scorer hashes, benchmark settings, per-suite correct counts, and aggregate numeric memory/throughput/KL measurements. The original archives are independently audited and remain private.

Every file `{model_id}_{variant_id}.csv` contains exactly 516 lines of outcomes after its header:

| Column | Meaning |
| --- | --- |
| suite_id | Zero-based index in `manifest.json`'s `suite_names`. |
| item_index | Zero-based line index in the corresponding frozen `data/{suite}.jsonl`. Repeated across variants for paired statistical analysis. |
| ok | 1 if the recorded scorer accepted the answer; 0 otherwise. |

The numeric identifiers are derived from the pinned public configuration and fixture order, not generated answer text. Suite ordering and dataset SHA-256 are recorded so the same item index resolves consistently. Variant IDs are model-specific and resolve through the manifest. Reference-only KL ratio and divergence fields are null. The score of a suite is `100 * passed / suite_count`; macro accuracy weights six suites equally rather than weighting by item counts.

This is a derived statistical dataset, not a raw-response dataset. Response contents, prompts, tool-call payloads, request logs, token-level outputs and generated text are omitted. The source archives remain available for private audit, not independent public regrading. Readers can reproduce paired accuracy analyses, retention, uncertainty estimates, memory/throughput comparisons and benchmark reruns using the code and pinned protocol, but cannot independently reassess the original scorer's verdict or inspect specific generated answers from this release alone.

Run from the repository root:

```sh
python -m qrc.scores
```

The validator checks exact schema, metadata, file set, item order, uniqueness, boolean outcomes and per-suite score reconciliation. The offline export entry point accepts the five audited roots and exact archive files in manifest order; it verifies archive hashes, CRC and each selected file byte-for-byte before deriving the new dataset. It can also extend a validated previous public cohort with newly audited roots and archives using `--previous`; the output must be a separate empty directory. No raw results are copied into this directory.
