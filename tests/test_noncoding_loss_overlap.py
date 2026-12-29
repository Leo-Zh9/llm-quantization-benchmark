"""Regression for aligned loss definitions, exact null and public receipts."""
from fractions import Fraction
from pathlib import Path

from qrc.noncoding_loss_overlap import analyze, counts, load, summarize, upper_tail


def test_conditioning_and_empty_sets():
    assert counts([1, 1, 0, 1], [0, 1, 0, 0],
                  [1, 1, 1, 0], [0, 0, 0, 0]) == (2, 1, 2, 1)
    assert summarize(0, 0, 0, 0, None)["expected"] is None
    assert summarize(3, 0, 0, 0, Fraction(0))["jaccard"] is None
    assert summarize(3, 1, 0, 0, Fraction(0))["jaccard"] == 0


def test_stratified_exact_upper_tail():
    # Two strata of two jointly-correct items and one loss each per model.
    # Both overlap with probability 1/4 under the independent uniform-position null.
    assert upper_tail([(2, 1, 1, 1), (2, 1, 1, 1)]) == Fraction(1, 4)
    assert upper_tail([(2, 1, 1, 1), (2, 1, 1, 0)]) == Fraction(3, 4)
    assert upper_tail([(0, 0, 0, 0), (2, 1, 1, 1)]) == Fraction(1, 2)


def test_fixed_archive_overlap():
    root = Path(__file__).resolve().parents[1] / "noncoding-scores"
    result = analyze(load(root))
    expected = {
        "Q4_K_M": [(295, 35, 16, 6), (290, 29, 4, 1), (306, 15, 5, 0)],
        "Q5_K_M": [(295, 24, 12, 4), (290, 18, 4, 1), (306, 14, 4, 1)],
    }
    for quant, pairs in result.items():
        assert [tuple(row["total"][k] for k in ("n", "a", "b", "o"))
                for row in pairs.values()] == expected[quant]
        for row in pairs.values():
            assert sum(s["expected"] for s in row["suites"].values()) == row["total"]["expected"]
    assert [round(row["conditional_tail"], 6) for row in result["Q4_K_M"].values()] == [
        Fraction("0.020166"), Fraction("0.484294"), Fraction(1)]
    assert "holm" not in result["Q4_K_M"]["Qwen–EXAONE"]
    assert round(result["Q4_K_M"]["Qwen–Nemotron"]["holm"], 6) == Fraction("0.968589")
    assert result["Q4_K_M"]["EXAONE–Nemotron"]["holm"] == 1
    assert all("holm" not in row for row in result["Q5_K_M"].values())
