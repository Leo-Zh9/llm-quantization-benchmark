"""Reproduce the published five-suite score archive without a GPU."""
from hashlib import sha256
from pathlib import Path

from qrc.noncoding_scores import CONTROLLED, EXAONE, NEMOTRON, QWEN, verify_archive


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


def test_controlled_score_archive():
    path = Path(__file__).resolve().parents[1] / "noncoding-scores" / f"{CONTROLLED}-scores.zip"
    raw = path.read_bytes()
    assert len(raw) == 30325
    assert sha256(raw).hexdigest() == "fefb0d0d6153b1ce8a70c5d1951485e6cd3c55b3d2ada03079193d824aaeaa56"
    summary = verify_archive(raw, CONTROLLED, "336d8432b351bf72d9f66421239345f94e17347e",
                             "d7d08f83557a0edd6b6161ec7d78a671a8ce27b2")
    assert summary["included_suites"] == [1, 2, 3, 4, 5]
    assert summary["excluded_suites"] == [0]
    assert summary["coding_executed"] is False
    assert summary["total_requests"] == 2616
    assert summary["role_order"] == ["reference", "k-none", "k-cal", "iq-none", "iq-cal", "reference-repeat"]
    conditions = summary["analysis"]["conditions"]
    assert [row["correct"] for row in conditions] == [335, 309, 328, 311, 311, 336]
    assert [sum(x["lost"] for x in row["suites"]) for row in conditions] == [0, 64, 40, 59, 57, 0]
    assert [sum(x["gained"] for x in row["suites"]) for row in conditions] == [0, 38, 33, 35, 33, 1]
    contrasts = summary["analysis"]["contrasts"]
    assert [round(contrasts[k]["macro_pp"], 6) for k in (
        "k_cal_minus_none", "iq_cal_minus_none", "iq_minus_k_interaction",
        "reference_repeat_minus_reference",
    )] == [3.277778, 0.666667, -2.611111, 0.25]
    assert all(lo <= 0 <= hi for lo, hi in (v["macro_interval_pp"] for v in contrasts.values()))
    roles = summary["provenance"]["roles"]
    assert roles[0]["artifact"] == roles[5]["artifact"]
    assert roles[0]["packed_sha256"] == roles[5]["packed_sha256"]
    assert "bench" not in roles[5]
    assert summary["kl_chunks"] is None


def test_exaone_score_archive():
    path = Path(__file__).resolve().parents[1] / "noncoding-scores" / f"{EXAONE}-scores.zip"
    raw = path.read_bytes()
    assert len(raw) == 20486
    assert sha256(raw).hexdigest() == "6d57bdd774e729972604aeb32575e7440405ec723a4d797eaa1b8c3c2542c08b"
    summary = verify_archive(raw, EXAONE, "23ad8da17761f7accf2a0aefb0f8b8cff65ff22d",
                             "145f539398cbf33714dd75cd6404e7d5553d7fbb")
    assert summary["included_suites"] == [1, 2, 3, 4, 5]
    assert summary["excluded_suites"] == [0]
    assert summary["coding_executed"] is False
    assert summary["total_requests"] == 1744
    assert summary["role_order"] == ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M"]
    conditions = summary["analysis"]["conditions"]
    assert [row["correct"] for row in conditions] == [349, 351, 347, 342]
    assert [[x["correct"] for x in row["suites"]] for row in conditions] == [
        [98, 80, 36, 73, 62], [101, 79, 36, 73, 62],
        [100, 75, 36, 73, 63], [94, 81, 36, 73, 58],
    ]
    assert [sum(x["lost"] for x in row["suites"]) for row in conditions] == [0, 12, 19, 24]
    assert [sum(x["gained"] for x in row["suites"]) for row in conditions] == [0, 14, 17, 17]
    assert all(row["suites"][i]["discordant"] == 0 for row in conditions for i in (2, 3))
    assert [round(row["macro_accuracy_pct"], 6) for row in conditions] == [
        83.416667, 83.75, 83.166667, 81.916667,
    ]
    contrasts = summary["analysis"]["contrasts"]
    assert [round(contrasts[str(i)]["macro_pp"], 6) for i in (1, 2, 3)] == [0.333333, -0.25, -1.5]
    assert all(lo <= 0 <= hi for lo, hi in (v["macro_interval_pp"] for v in contrasts.values()))
    roles = summary["provenance"]["roles"]
    assert [r["native_json"] for r in roles] == [80] * 4
    assert all(r["task_layers"] == 31 and r["vram_layers"] == [31, 31] for r in roles)
    assert summary["kl_chunks"] is None
    assert summary["kl_full_offload_attested"] is None


def test_nemotron_score_archive():
    path = Path(__file__).resolve().parents[1] / "noncoding-scores" / f"{NEMOTRON}-scores.zip"
    raw = path.read_bytes()
    assert len(raw) == 20504
    assert sha256(raw).hexdigest() == "27f84f067b9757de3c5466539c6d424cb00733d7658a70c85a0c79db996093b4"
    summary = verify_archive(raw, NEMOTRON, "a761b5ccc799e2e618107d42b6508c9b5a472101",
                             "8e1e888be769ecb29070f24ce72f8f653fd80a98")
    assert summary["included_suites"] == [1, 2, 3, 4, 5]
    assert summary["excluded_suites"] == [0]
    assert summary["coding_executed"] is False
    assert summary["total_requests"] == 1744
    assert summary["role_order"] == ["BF16", "Q8_0", "Q5_K_M", "Q4_K_M"]
    conditions = summary["analysis"]["conditions"]
    assert [row["correct"] for row in conditions] == [355, 353, 358, 354]
    assert [[x["correct"] for x in row["suites"]] for row in conditions] == [
        [100, 75, 36, 77, 67], [98, 77, 36, 76, 66],
        [101, 78, 36, 76, 67], [99, 77, 36, 75, 67],
    ]
    assert [sum(x["lost"] for x in row["suites"]) for row in conditions] == [0, 7, 8, 10]
    assert [sum(x["gained"] for x in row["suites"]) for row in conditions] == [0, 5, 11, 9]
    assert all(row["suites"][2]["discordant"] == 0 for row in conditions)
    assert [round(row["macro_accuracy_pct"], 6) for row in conditions] == [
        85.166667, 84.666667, 85.583333, 84.833333,
    ]
    contrasts = summary["analysis"]["contrasts"]
    assert [round(contrasts[str(i)]["macro_pp"], 6) for i in (1, 2, 3)] == [-0.5, 0.416667, -0.333333]
    assert all(lo <= 0 <= hi for lo, hi in (v["macro_interval_pp"] for v in contrasts.values()))
    roles = summary["provenance"]["roles"]
    assert [r["native_json"] for r in roles] == [80] * 4
    assert all(r["task_layers"] == 43 and r["vram_layers"] == [43, 43] for r in roles)
    assert summary["kl_chunks"] is None
    assert summary["kl_full_offload_attested"] is None
