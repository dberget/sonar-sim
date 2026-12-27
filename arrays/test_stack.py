import unittest

import numpy as np

from stack import AREAS, GRID, WATER, Stack, drive, face
from stock import coupon


class PlateTests(unittest.TestCase):
    def test_water(self):
        p, v = face(GRID, "bare", skin=0)
        np.testing.assert_allclose(p, WATER)
        np.testing.assert_allclose(v, 1)

    def test_passive(self):
        for m, t in [("PZT", 4.4), ("1-3", 3.3)]:
            for front in ["bare", "epoxy", "filled", "dual"]:
                for back in ["light", "resin", "heavy"]:
                    tx = Stack(m, t, front, back).solve(GRID, AREAS["TX"])
                    self.assertTrue((tx["y"].real > 0).all())
                    self.assertTrue(((tx["eta"] <= 1) & (tx["eta"] >= 0)).all())
                    for ratio in [1, 2, 4]:
                        v, w = drive(tx, 80, ratio)
                        self.assertLessEqual(v / ratio, 70.001)
                        self.assertLessEqual(v * ratio * abs(tx["y"]).max(), 1.701)
                        self.assertLessEqual(w, 80.001)

    def test_area(self):
        plate = Stack("PZT", 4.4, "filled", "light")
        a = plate.solve(GRID, AREAS["A"])
        b = plate.solve(GRID, AREAS["B"])
        np.testing.assert_allclose(a["y"], b["y"] * 4 / 3)
        np.testing.assert_allclose(a["eta"], b["eta"])

    def test_static(self):
        self.assertAlmostEqual(coupon()[0]["rx_static_pf"], 488.89, places=2)
