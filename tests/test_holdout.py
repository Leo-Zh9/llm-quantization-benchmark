import pytest

from qrc.holdout import aggregate_errors, validate_groups
from qrc.predict import QUANTS


def test_disjoint_model_and_family_groups():
    train = {"a": "A", "b": "B", "c": "C"}
    assert validate_groups(train, {"d": "D"}) == {**train, "d": "D"}
    with pytest.raises(ValueError, match="checkpoint"):
        validate_groups(train, {"a": "D"})
    with pytest.raises(ValueError, match="families"):
        validate_groups(train, {"a2": "A"})
    with pytest.raises(ValueError, match="three"):
        validate_groups({"a": "A", "b": "B"}, {"d": "D"})


def test_aggregate_holdout_labels_never_influence_predictions():
    train = [{"model": m, "suite": "all", "quant": q, "loss": y,
              "kl": x, "disagreement": x}
             for m, x, y in [("a", 0, 2), ("b", 1, 8)] for q in QUANTS]
    held_out = [{"model": "d", "suite": "all", "quant": q, "loss": 9,
                 "kl": .5, "disagreement": .5} for q in QUANTS]
    rows, errors = aggregate_errors(train, held_out, "all", "loss")
    assert errors == {"format": 4, "kl": 4, "disagreement": 4}
    for r in held_out:
        r["loss"] = 1
    altered, _ = aggregate_errors(train, held_out, "all", "loss")
    assert [{k:v for k,v in r.items() if k != "observed"} for r in rows] == [
        {k:v for k,v in r.items() if k != "observed"} for r in altered]


def test_undefined_target_not_counted_as_zero():
    train = [{"suite": "coding", "quant": q, "loss": 2}
             for q in QUANTS]
    assert aggregate_errors(train, [{"suite": "coding", "quant": "Q4_K_M", "loss": None}],
                            "coding", "loss") == ([], {})
