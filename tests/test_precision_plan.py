from math import sqrt
from pathlib import Path
import unittest

from qrc.precision_plan import Z95, ZUP, count, load, plan, tables, upper

ROOT = Path(__file__).resolve().parents[1]


class PrecisionPlanTests(unittest.TestCase):
    def test_wilson_boundaries(self):
        self.assertAlmostEqual(upper(0, 36), ZUP**2 / (36 + ZUP**2))
        self.assertAlmostEqual(upper(36, 36), 1)
        self.assertTrue(0 < upper(0, 120) < upper(0, 36))
        self.assertTrue(all(upper(k, 36) <= upper(k + 1, 36) for k in range(36)))
        with self.assertRaises(ValueError):
            upper(4, 3)
        with self.assertRaises(ValueError):
            upper(0, 0)

    def test_minimum_integer_sample(self):
        self.assertEqual(count(0, .05), 1)
        for p in (.01, .1, .5, 1):
            for h in (.02, .05):
                n = count(p, h)
                self.assertLessEqual(Z95*sqrt(p/n), h + 1e-12)
                self.assertGreater(Z95*sqrt(p/(n - 1)), h - 1e-12)
        self.assertGreaterEqual(count(.1, .02), count(.1, .05))
        self.assertGreaterEqual(count(.2, .05), count(.1, .05))
        with self.assertRaises(ValueError):
            count(1.01, .05)

    def test_exact_score_cohort_and_planning_values(self):
        rows = list(plan(load(ROOT / "scores")))
        self.assertEqual(len(rows), 18)
        q4_reasoning = next(r for r in rows if r[:2] == ("Q4_K_M", "reasoning"))
        self.assertEqual(q4_reasoning[2], 120)
        self.assertEqual(q4_reasoning[3][0], 48)
        self.assertEqual(q4_reasoning[3][6:], (730, 4562))
        q4_tools = next(r for r in rows if r[:2] == ("Q4_K_M", "tools"))
        self.assertEqual(q4_tools[4][0], 34)
        self.assertEqual(q4_tools[4][6:], (795, 4965))
        zero = next(r for r in rows if r[:2] == ("Q8_0", "longctx"))
        self.assertEqual(zero[3][0], 0)
        self.assertEqual(zero[3][6:], (108, 672))

    def test_report_reproduces(self):
        report = (ROOT / "reports/precision-planning.md").read_text()
        recorded = report.split("<!-- BEGIN GENERATED TABLES -->", 1)[1].split(
            "<!-- END GENERATED TABLES -->", 1
        )[0].strip()
        actual = tables(load(ROOT / "scores"))
        self.assertEqual(actual, recorded)
        self.assertTrue(actual.endswith("| Total | 516 | 3291 | 20559 |"))
