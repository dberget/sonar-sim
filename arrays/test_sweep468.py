import unittest

import numpy as np

import elements468 as m
from sector468 import pattern
from sweep468 import sweep


class TestSweep(unittest.TestCase):
    def test_pitch_and_spacing(self):
        arr = m.layout(2, 5, 136).reshape(3, 156, 3)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(arr, axis=1), axis=-1), 0.136 / 156
        )
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(arr.mean(1), axis=0), axis=-1), 0.005
        )

    def test_sector_power(self):
        np.testing.assert_allclose((pattern(m.ANGLE) ** 2).sum(0), 1)
        np.testing.assert_allclose(pattern(np.pi / 4), np.sqrt(0.5))

    def test_reference(self):
        rows = list(sweep(8, 2, 146))
        dip = {(r[3], r[4], r[5]): r[6] for r in rows}
        self.assertAlmostEqual(dip[0, 0, "all"], 1.022, places=2)
        self.assertGreater(dip[0, 0, "upper2"], 3)
        self.assertEqual(dip["broad", 0, "all"], 0)
