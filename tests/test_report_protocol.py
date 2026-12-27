from types import SimpleNamespace
import pytest

from qrc import report
from qrc.suites import LABELS


def test_report_does_not_publish_partial_ladder(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(report, "all_models", lambda: [SimpleNamespace(slug="partial", released="2025-01-01")])
    monkeypatch.setattr(report, "collect", lambda m: {"quality": {"BF16": {}}})
    def invalid(m):
        raise ValueError("missing quant")
    monkeypatch.setattr(report, "validate", invalid)
    with pytest.raises(ValueError, match="missing quant"):
        report.build()
    assert not list((tmp_path / "reports").iterdir())


def test_zero_baseline_does_not_average_different_suites(monkeypatch):
    m = SimpleNamespace(reference="BF16", quants={"BF16": "", "Q4": ""})
    monkeypatch.setattr(report, "_items", lambda *args: {})
    ref = {"tasks": {s: {"score": 0 if s == "tools" else 80} for s in LABELS},
           "tasks_env": {"gpu": "Tesla T4"}}
    q = {"tasks": {s: {"score": 0 if s == "tools" else 76} for s in LABELS}}
    rows = report.table_rows(m, {"quality": {"BF16": ref, "Q4": q}, "speed": {}})
    row = rows[1]
    assert row["overall"] is None
    assert row["macro_accuracy_pct"] == pytest.approx(76 * 5 / 6)
    assert row["macro_delta_pp"] == pytest.approx(-4 * 5 / 6)


def test_vram_selection_stays_on_quality_gpu():
    row = {"quality_gpu": "tesla-t4", "speed": {"tesla-t4": {"vram8k": 5000},
                                                "other": {"vram8k": 2000}}}
    assert report._vram(row) == 5000


def test_paired_outcomes_show_both_directions_when_accuracy_is_unchanged(monkeypatch):
    ref_items = {("coding", "a"): True, ("coding", "b"): False,
                 ("reasoning", "a"): True, ("reasoning", "b"): False}
    quant_items = {("reasoning", "b"): False, ("coding", "b"): True,
                   ("coding", "a"): False, ("reasoning", "a"): True}
    monkeypatch.setattr(report, "_items", lambda m, q: ref_items if q == "BF16" else quant_items)
    m = SimpleNamespace(reference="BF16", quants={"BF16": "", "Q4": ""})
    ref = {"tasks": {s: {"score": 50} for s in LABELS}, "tasks_env": {"gpu": "Tesla T4"}}
    q = {"tasks": {s: {"score": 50} for s in LABELS}}
    reference, row = report.table_rows(m, {"quality": {"BF16": ref, "Q4": q}, "speed": {}})
    assert reference["lost"] == reference["gained"] == 0
    assert row["macro_delta_pp"] == 0
    assert row["lost"] == row["gained"] == 1
    assert row["flips"] == 50
    assert row["paired_by_suite"] == {"coding": (1, 1), "reasoning": (0, 0)}


def test_verdict_identifies_context_budget():
    row = {"quant": "BF16", "reference": True, "overall": 100, "size_gb": 3,
           "quality_gpu": "tesla-t4", "speed": {"tesla-t4": {"vram8k": 5000}}}
    assert "6 GB at 8k context use BF16" in report.verdict([row])
