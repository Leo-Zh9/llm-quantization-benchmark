# Five-suite scores-only archive contract

This module implements the private derivative and verifier described in the
[preregistered protocol](noncoding-cohort-protocol.md). It does not start
models or conduct a benchmark; no result is implied by the implementation.

The future runner supplies a trusted private scratch root, explicit ordered
raw outcome paths for each of the fixed five suites and immutable roles, and
the sanitized provenance record. It must verify the actual Git source
commit/tree, Wikitext test bytes, compatibility evidence, model and binary
bytes, GPU identity and every startup placement before constructing that
record. Hashes and booleans in the derivative are audit receipts, not an
independent attestation of hardware authenticity. The verifier does not
authenticate the caller or establish which model actually generated text.

`qrc.noncoding_scores.derive_archive` validates private outcome files,
reads the five frozen task datasets, checks static coding-file hash without
loading its tasks, and re-scores each response using the five named,
unchanged pure scorers. It never invokes coding or downloads HumanEval.
Exact IDs, order, booleans, error-free rows and native tool-call structure
must reconcile. Optional null usage/finish values and non-object parsed tool arguments are retained for the unchanged scorer, not treated as successful native calls. Controlled calibrated and uncalibrated packed/artifact digests must differ; the Qwen derived F16 digest must differ from the pinned BF16 source. Actual conversion shape/type checks remain the trusted runner’s responsibility. Each CSV contains the original numeric suite ordinal,
within-suite zero-based ordinal and 0/1 score. The fixed summary records
only validated enum/numeric/hash fields, full provenance pins, private raw
file digests, CSV digests, paired counts and frozen bootstrap analysis.
No response content, tool arguments, prompts, logs or paths are members.

`verify_archive` requires the independently expected source commit and
tree. It accepts only the canonical fixed member set and exact numeric
rows, recomputes paired statistics and 2,000 bootstrap draws, and checks
all derivative digests. ZIP members are stored uncompressed so the
byte-canonical package does not depend on a compression-library version.
The source verifier deliberately cannot re-grade private raw responses from
the derivative; that limitation remains visible in reporting.

`publish_checked` verifies the safe derivative before opening any file in
the captured output directory. It writes only those checked bytes into a
fresh mode-0600 file there, fsyncs, checks bounded staged bytes and validates
again, then performs a same-directory Linux atomic no-replace rename and
directory fsync. Input traversal and output staging use no-follow directory descriptors, single-inode checks and bounded reads; cleanup checks inode ownership before unlinking. This is a trusted single-writer directory contract, not isolation against another process with arbitrary concurrent write access. Existing paths, unsupported no-replace rename, incomplete
archives and failed verification do not publish a result. A hard crash may
leave only temporary score-only bytes, not an eligible final archive.
There is no raw archive, cross-filesystem rename fallback or public
ingestion. Keep exceptions from the private regrade in coarse diagnostic
logs; raw scorer output must not escape the temporary workspace.

The private runner still has to be implemented and reviewed before any
Kaggle submission, and the exact implementation source pinned for that run.
