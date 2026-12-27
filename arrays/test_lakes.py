import unittest

import numpy as np

from lake_picture import dip
from lake_sweep import arr, bottom, rs, wave
from random_lakes import KINDS, sector


class LakeTests(unittest.TestCase):
    def test_scene_geometry(self):
        for kind in KINDS:
            chunks, _ = sector(kind, 344)
            repeat, _ = sector(kind, 344)
            for (a, b, _), (x, y, _) in zip(chunks, repeat, strict=True):
                np.testing.assert_array_equal(a, x)
                np.testing.assert_array_equal(b, y)
                self.assertTrue(len(a) == len(b) > 0)
                self.assertTrue(np.isfinite(b).all())

    def test_bottom(self):
        for angle in [10, 12, 19]:
            signal = wave(arr, rs.mean(), angle, 0)
            x = np.tile(signal[:, None], (1, len(rs)))
            x[:, 6] *= 1000
            self.assertAlmostEqual(bottom(x)[0], angle, delta=0.5)

    def test_visibility(self):
        a = np.arange(4, 8, 0.05)
        x = np.zeros_like(a) + 0.25
        x[33] = 1
        self.assertEqual(dip(x, a, 6, 30), 0)
        x[47] = 1
        self.assertAlmostEqual(dip(x, a, 6, 30), 6.0206, places=3)
