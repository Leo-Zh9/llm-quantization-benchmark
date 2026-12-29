from fractions import Fraction as F
from pathlib import Path

import pytest

from qrc.phase_break_even import OUTPUTS, Rates, analyze, compare, load, phase, render

ROOT = Path(__file__).resolve().parents[1]


def rates(pp, tg, pp_sd=0, tg_sd=0):
    return Rates(F(pp), F(tg), F(pp_sd), F(tg_sd))


def test_exact_phase_signs_equalities_and_reverse_crossover():
    a = (100, 10)
    assert phase(a, a) == ("tie", None)
    assert phase(a, (200, 10)) == ("candidate", None)
    assert phase(a, (100, 20)) == ("candidate", None)
    assert phase(a, (50, 10)) == ("comparator", None)
    assert phase(a, (100, 5)) == ("comparator", None)
    assert phase(a, (50, 20)) == ("above", F(200))
    assert phase(a, (200, 5)) == ("below", F(50))


def test_sensitivity_stable_exact_bounds_and_scenarios():
    value = compare(rates(100,10), rates(50,20,5))
    assert value["phase"] == value["sd_phase"] == "above"
    assert value["threshold"] == 200
    assert value["sd_threshold"] == (F(1800,11), F(2200,9))
    a,b,ratio,interval = value["scenarios"][100]
    assert a == 20 and b == 25 and ratio == F(4,5)
    assert interval[1] < 1
    assert value["scenarios"][1000][3][0] > 1


def test_sensitivity_no_fake_finite_range_when_phase_can_change():
    value = compare(rates(100,10,20), rates(95,20,20))
    assert value["phase"] == "above" and value["sd_phase"] == "ambiguous"
    assert value["sd_threshold"] is None
    assert value["scenarios"][1000][3][0] > 1
    # Equal decode rates are not a crossover; if their intervals can swap,
    # the exact threshold can become arbitrarily large, so publish no range.
    v = compare(rates(100,10,0,1), rates(50,10,0,1))
    assert v["phase"] == "comparator" and v["sd_phase"] == "ambiguous"
    assert v["sd_threshold"] is None
    # If the sensitivity rectangle includes a nonpositive rate, no
    # physically meaningful timing rectangle is available.
    v = compare(rates(100,10,100), rates(200,20))
    assert v["sd_phase"] is None and v["scenarios"][100][3] is None


def test_fixed_public_input_and_all_scenarios_reported():
    z = analyze(load(ROOT))
    original, five = z.values()
    assert (len(original),len(five)) == (6,3)
    for models in z.values():
        for pairs in models.values():
            assert len(pairs) == 3
            assert all(tuple(row["scenarios"]) == OUTPUTS for row in pairs.values())
            # Both quant candidates beat the reference at 100 and 1,000
            # tokens in the exact hypothetical rectangle, not real runtime.
            for pair in ("BF16 → Q4_K_M", "BF16 → Q5_K_M"):
                assert all(pairs[pair]["scenarios"][n][3][0] > 1 for n in (100,1000))
    original_q4_vs_q5 = [row["Q5_K_M → Q4_K_M"] for row in original.values()]
    assert sum(r["sd_phase"] == "comparator" for r in original_q4_vs_q5) == 3
    assert sum(r["scenarios"][100][3][0] > 1 for r in original_q4_vs_q5) == 3
    ne = five["nemotron-3-nano-4b"]["Q5_K_M → Q4_K_M"]
    assert ne["phase"] == "below" and ne["sd_phase"] == "ambiguous"
    assert 111 < ne["threshold"] < 112
    assert ne["scenarios"][1000][2] < 1 < ne["scenarios"][1000][3][1]
    text = (ROOT / "reports" / "prefill-decode-break-even.md").read_text()
    assert text.split("<!-- BEGIN GENERATED TABLES -->\n",1)[1].split("<!-- END GENERATED TABLES -->",1)[0].rstrip() == render(z).rstrip()


def test_historical_receipt_fails_closed(tmp_path):
    fake = tmp_path/"results/gemma-4-e2b-it/speed/tesla-t4/BF16.json"
    fake.parent.mkdir(parents=True)
    fake.write_bytes(b"{}")
    with pytest.raises(ValueError, match="historical speed receipt differs"):
        load(tmp_path)
