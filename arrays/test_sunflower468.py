import unittest

import numpy as np

import ping468 as p
from sun_trials import echo
from sunfit468 import SunFit, wave
from sunflower468 import geometry


class SunflowerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arr = geometry("180x32")
        cls.rs = 28 + np.arange(120) * 0.025
        cls.fit = SunFit(cls.rs, cls.arr)

    def test_layout(self):
        for design in [124, 24, 32, "160x24", "180x32"]:
            arr = geometry(design)
            self.assertEqual(arr.shape, (468, 3))
            f = 1000 * arr[:, [0, 2]] * [1, np.sqrt(2)]
            d = abs(f[:, None] - f[None, :]) / [3.5, 0.7]
            self.assertGreater(d.max(2)[np.triu_indices(468, 1)].min(), 1)

    def test_rotation(self):
        r = p.R
        v = wave(self.arr, r, 5.3, 4.6)
        q = echo(r, 5.3, 4.6, 1.2, np.array([2 * r / p.C]), self.arr)[:, 0]
        self.assertGreater(
            abs(np.vdot(v, q)) / (np.linalg.norm(v) * np.linalg.norm(q)), 0.99999
        )

    def test_unknown_spacing(self):
        r = self.rs.mean()
        for sep in [0.29, 0.3556, 0.465]:
            delta = np.rad2deg(0.5 * sep / r)
            y = wave(self.arr, r, 6 - delta, 3) + 0.76j * wave(
                self.arr, r, 6 + delta, 3.8
            )
            pos, score = self.fit.estimate(y)
            self.assertGreater(score, 3)
            self.assertAlmostEqual(np.deg2rad(pos[1] - pos[0]) * r, sep, delta=0.035)

    def test_controls(self):
        r = self.rs.mean()
        for x in [np.zeros(468, dtype="F"), wave(self.arr, r, 6, 2)]:
            self.assertEqual(self.fit.estimate(x)[1], 0)
