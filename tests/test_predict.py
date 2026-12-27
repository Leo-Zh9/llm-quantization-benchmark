import unittest
from qrc.predict import estimate, evaluate, log_ratio, QUANTS


class PredictionTest(unittest.TestCase):
    def test_zero_anchor_is_not_silently_imputed(self):
        with self.assertRaises(ValueError):
            log_ratio(1, 0)

    def test_checkpoint_and_family_are_held_out_together(self):
        # Same family shares a loss pattern that cannot leak into training.
        rows = [{"model": m, "suite": "all", "quant": q, "loss": y, "delta": -y,
                 "kl": j, "disagreement": j}
                for m, y in [("a", 0), ("b", 0), ("c", 30)]
                for j, q in enumerate(QUANTS)]
        own = evaluate(rows, {m:m for m in ("a", "b", "c")})
        family = evaluate(rows, {"a":"shared", "b":"shared", "c":"other"})
        self.assertEqual(own["loss", "format"], (20, 9))
        self.assertEqual(family["loss", "format"], (30, 9))

    def test_undefined_loss_does_not_remove_delta(self):
        rows = [{"model": m, "suite": "all", "quant": q, "loss": y, "delta": 10,
                 "kl": j, "disagreement": j}
                for m, y in [("a", None), ("b", 0), ("c", 0)]
                for j, q in enumerate(QUANTS)]
        metrics = evaluate(rows, {m:m for m in ("a", "b", "c")})
        self.assertEqual(metrics["loss", "format"], (0, 6))
        self.assertEqual(metrics["delta", "format"], (0, 9))

    def test_residual_features_centered_on_train_only(self):
        train = [{"quant": q, "loss": v, "kl": x}
                 for q in QUANTS for x, v in [(1, 2), (3, 6)]]
        test = [{"quant": q, "loss": 999, "kl": 5} for q in QUANTS]
        self.assertEqual(estimate(train, test, "loss", "kl"), [10,10,10])


if __name__ == "__main__":
    unittest.main()
