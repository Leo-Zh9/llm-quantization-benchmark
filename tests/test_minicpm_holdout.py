import pytest

from qrc import minicpm_holdout, size_evidence, predict


def test_frozen_mini_cpm_holdout():
    result = minicpm_holdout.evaluate()
    assert result["training"] == size_evidence.TRAIN
    assert len(result["training"]) == 6
    assert set(result["test"]) == {*size_evidence.HOLDOUT, "minicpm5-1b"}
    assert not set(result["training"]) & set(result["test"])
    models = result["results"]
    for name, expected in (
        ("granite-4.0-h-micro", (1.1095415518821665, 1.0772229104970954, 1.7489337518591934)),
        ("lfm2.5-1.2b-instruct", (2.8966000683402884, 2.765398279821317, 4.441825471600135)),
        ("minicpm5-1b", (7.28286081171542, 7.130175972909953, 8.271482110032302)),
    ):
        fields = models[name]["aggregate"]
        assert tuple(fields["all/loss"]["mae_pp"].values()) == pytest.approx(expected)
        for row in fields.values():
            assert [r["quant"] for r in row["predictions"]] == list(predict.QUANTS)
    mini = models["minicpm5-1b"]
    assert tuple(mini["aggregate"]["all/delta"]["mae_pp"].values()) == pytest.approx(
        (4.12037037037037, 4.052433574770686, 4.315386781897292))
    assert mini["item_loss"]["n"] == 1158
    assert mini["item_loss"]["equal_config"] == pytest.approx(
        (0.1157439221896036, 0.11367540563597181))
