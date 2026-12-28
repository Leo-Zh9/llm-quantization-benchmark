import pytest

from qrc import predict, size_evidence as size


def test_bootstrap_constant_contrast():
    assert size.bootstrap([[1, 1], [0, 0]], [[0, 0], [0, 0]], draws=100) == (50, 50, 50)


def test_public_scores_reproduce_frozen_predictors():
    rows, metrics = size.load()
    for model in size.TRAIN:
        expected, _ = predict.observations(size.ROOT / "results", model)
        actual = size.observations(rows, metrics, model)
        assert expected == actual
    for model, expected in [("qwen3.5-0.8b", -8.75), ("granite-4.0-h-1b", -0.99537037037),
                            ("granite-4.0-h-micro", -4.375)]:
        delta = size.macro(rows[model, "Q4_K_M"]) - size.macro(rows[model, "BF16"])
        assert delta == pytest.approx(expected)
