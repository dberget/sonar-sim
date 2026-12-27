import unittest

import numpy as np

import ping468 as p
from coherent468 import Fit, acquire, clean, rejector, selector, steering
from joint_trials import echo


class CoherentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = Fit(29.4875)

    def test_quiet_and_single(self):
        for y in [np.zeros(468, complex), steering(p.R, 6, 2)]:
            self.assertEqual(self.fit.estimate(y)[1], 0)

    def test_projection(self):
        x = steering(p.R, 12, 0)
        u = rejector(p.R)
        self.assertLess(np.linalg.norm(clean(x, u)[p.MIDDLE]), 0.01)
        self.assertLess(np.linalg.norm(clean(clean(x, u), u) - clean(x, u)), 1e-4)

    def test_wavefront(self):
        x = echo(p.R, 6, -4, 0, np.array([2 * p.R / p.C]))[:, 0]
        y = steering(p.R, 6, -4)
        self.assertGreater(
            abs(np.vdot(x, y)) / (np.linalg.norm(x) * np.linalg.norm(y)), 0.99999
        )

    def test_spacing_is_free(self):
        for distance in [0.28, 0.3556, 0.48, 0.56]:
            delta = np.rad2deg(distance / 2 / p.R)
            y = steering(p.R, 6 - delta, 3) + 1j * steering(p.R, 6 + delta, 3)
            angles, dip = self.fit.estimate(y)
            self.assertGreater(dip, 3)
            self.assertAlmostEqual(
                p.R * np.deg2rad(angles[1] - angles[0]), distance, delta=0.04
            )

    def test_automatic_range(self):
        x = np.zeros((468, 120), dtype="F")
        x[:, 14] = steering(p.R, 5, 0)
        x[:, 16] = 0.8 * x[:, 14]
        x[:, 72] = 0.5 * x[:, 14]
        self.assertEqual(
            acquire(x, 28 + np.arange(120) * 0.025, selector(29.5)), (14, 72)
        )
