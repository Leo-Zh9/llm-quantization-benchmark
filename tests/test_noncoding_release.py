"""Reproduce the published five-suite score archive without a GPU."""
from hashlib import sha256
from pathlib import Path

from qrc.noncoding_scores import QWEN, verify_archive


def test_qwen17_score_archive():
    path = Path(__file__).resolve().parents[1] / "noncoding-scores" / f"{QWEN}-scores.zip"
    raw = path.read_bytes()
    assert len(raw) == 21036
    assert sha256(raw).hexdigest() == "48c696f5cbb2b21b6f4fbd5f924dd72e079999fb40f5e2f3db8710aff036f92b"
    summary = verify_archive(raw, QWEN, "336d8432b351bf72d9f66421239345f94e17347e",
                             "d7d08f83557a0edd6b6161ec7d78a671a8ce27b2")
    assert summary["included_suites"] == [1, 2, 3, 4, 5]
    assert summary["excluded_suites"] == [0]
    assert summary["coding_executed"] is False
    assert summary["total_requests"] == 1744
    conditions = summary["analysis"]["conditions"]
    assert [row["correct"] for row in conditions] == [324, 328, 322, 313]
    assert [sum(x["lost"] for x in row["suites"]) for row in conditions] == [0, 17, 32, 45]
    assert [sum(x["gained"] for x in row["suites"]) for row in conditions] == [0, 21, 30, 34]
