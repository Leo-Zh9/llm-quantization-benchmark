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
