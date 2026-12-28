import math

import pytest

from qrc import predict, tail_excess


def test_tail_excess_fixed_formula_and_invalid_anchor():
    anchor = {"kld_p99": 1, "kld_mean": 0.2}
    assert tail_excess.tail_excess(anchor, anchor) == 0
    assert tail_excess.tail_excess({"kld_p99": 8, "kld_mean": 0.8}, anchor) == pytest.approx(math.log(2))
    with pytest.raises(ValueError):
        tail_excess.tail_excess({"kld_p99": 0, "kld_mean": 0.8}, anchor)
    with pytest.raises(ValueError):
        tail_excess.tail_excess(anchor, {"kld_p99": 1, "kld_mean": float("nan")})


def test_only_original_development_split_and_fixed_loo():
    assert set(tail_excess.TRAIN) == {"gemma-4-e2b-it", "gemma-4-e4b-it",
        "llama-3.2-3b-instruct", "ministral-3-3b-instruct-2512",
        "qwen3.5-2b", "qwen3.5-4b-serial"}
    rows = tail_excess.development()
    assert len(rows) == 6 * 3 * 7
    result = tail_excess.evaluate(rows)
    for target in tail_excess.TARGETS:
        for suite in ("all", *predict.SUITES):
            baseline = predict.evaluate(rows, tail_excess.TRAIN, suite)
            for method in ("format", "kl"):
                assert result[f"{suite}/{target}"]["mae_pp"][method] == pytest.approx(baseline[target, method][0])
    assert result["all/loss"]["mae_pp"]["tail_excess"] == pytest.approx(6.011, abs=0.001)
    assert result["all/delta"]["mae_pp"]["tail_excess"] == pytest.approx(1.764, abs=0.001)
    fitted = tail_excess.frozen_fit(rows)
    for row in rows:
        for target in tail_excess.TARGETS:
            if row[target] is None:
                continue
            train = [r for r in rows if r["suite"] == row["suite"] and r[target] is not None]
            model = fitted[f"{row['suite']}/{target}"]["tail_excess"]
            q = row["quant"]
            predicted = model["means"][q] + model["slope"] * (row["tail_excess"] - model["centers"][q])
            assert predicted == pytest.approx(predict.estimate(train, [row], target, "tail_excess")[0])
    with pytest.raises(ValueError):
        tail_excess.evaluate(rows[:-1] + [{**rows[-1], "model": "outside-family"}])


def test_red_flags_are_fixed_not_fitted():
    assert tail_excess.red_flags(-5, -4.99, "delta", "all")["severe_false_negative"]
    assert not tail_excess.red_flags(-5, -5, "delta", "all")["severe_false_negative"]
    assert tail_excess.red_flags(20, 19.99, "loss", "reasoning")["severe_false_negative"]
    assert not tail_excess.red_flags(20, 20, "loss", "reasoning")["severe_false_negative"]
    assert tail_excess.red_flags(-1, 1, "delta", "tools")["sign_reversal"]


def test_development_rejects_differing_kl_environment(monkeypatch):
    original = predict.read_json

    def changed(path):
        row = original(path)
        if path.name == "BF16.json" and path.parent.parent.name == "gemma-4-e4b-it":
            # Each quant is handled below too so the older within-model check
            # succeeds, leaving the new cross-checkpoint KL guard to catch it.
            row["kld_env"] = {**row["kld_env"], "chunks": 39}
        elif path.name in {q + ".json" for q in predict.QUANTS} and path.parent.parent.name == "gemma-4-e4b-it":
            row["kld_env"] = {**row["kld_env"], "chunks": 39}
        return row

    monkeypatch.setattr(predict, "read_json", changed)
    with pytest.raises(ValueError, match="inconsistent frozen KL environment"):
        tail_excess.development()
