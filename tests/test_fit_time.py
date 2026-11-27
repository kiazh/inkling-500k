import unittest

from scripts.fit_time import fit, predict


class FitTimeTests(unittest.TestCase):
    def test_linear(self) -> None:
        rows = [(0.0, 0.0), (100.0, 200.0), (200.0, 400.0), (300.0, 600.0)]
        c, d = fit(rows)
        self.assertAlmostEqual(c, 2.0)
        self.assertAlmostEqual(d, 0.0, places=12)
        self.assertAlmostEqual(predict(c, d, 1000), 2000.0)

    def test_quadratic(self) -> None:
        rows = [(0.0, 0.0), (10.0, 100.0), (20.0, 400.0), (30.0, 900.0)]
        c, d = fit(rows)
        self.assertAlmostEqual(c, 0.0, places=9)
        self.assertAlmostEqual(d, 1.0, places=12)
        self.assertAlmostEqual(predict(c, d, 40), 1600.0)


if __name__ == "__main__":
    unittest.main()
