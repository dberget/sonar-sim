import unittest

import numpy as np

from elements468 import layout as original
from hybrid_geometry import DESIGNS, layout
from sonar_images import EL, reconstruct, rs


class HybridTests(unittest.TestCase):
    def test_positions(self):
        for name, (length, angle, pattern, gap) in DESIGNS.items():
            p = layout(name).reshape(3, 156, 3)
            self.assertGreaterEqual(
                np.linalg.norm(np.diff(p, axis=1), axis=2).min(), 0.00078 - 1e-12
            )
            ctrl = original(angle, gap, length).reshape(p.shape)
            np.testing.assert_allclose(p[:, [0, -1]], ctrl[:, [0, -1]], atol=1e-14)
            if pattern == "regular":
                np.testing.assert_allclose(p, ctrl, atol=1e-14)
            else:
                self.assertGreater(np.abs(p - ctrl).max(), 0.0001)

    def test_group(self):
        x = np.zeros((len(EL), len(rs)))
        x[80, 60] = 1
        row = np.array([[60, 6.0, 0.0, 5.65, 6.35, 1, 1, 80, 1]])
        sharp = reconstruct(x, row, True)
        merged = reconstruct(x, row, True, group_m=0.45)
        self.assertAlmostEqual(EL[merged[:, 60].argmax()], 6.0)
        self.assertGreater(abs(EL[sharp[:, 60].argmax()] - 6.0), 0.25)
        np.testing.assert_array_equal(reconstruct(x, row, True, group_m=0.2), sharp)
        row[0, 8] = 0
        np.testing.assert_array_equal(reconstruct(x, row, True, group_m=0.45), x)
