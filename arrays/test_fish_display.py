import unittest

import numpy as np

from fish_scene import fish
from suppress import powers


class TestFishDisplay(unittest.TestCase):
    def test_bodies(self):
        a = fish(0.0, 0.0)
        b = fish(0.0, 12.0)
        self.assertEqual(len(a), 3)
        for (points, w, _), (rotated, _, _) in zip(a, b, strict=True):
            self.assertGreater(len(points), 1000)
            self.assertGreater(np.ptp(points[:, 0]), 0.5)
            self.assertTrue(np.all(np.isfinite(w)))
            np.testing.assert_allclose(
                np.linalg.norm(points, axis=1), np.linalg.norm(rotated, axis=1)
            )

    def test_rejection(self):
        x = np.eye(4, dtype="F")
        b = np.eye(4, dtype="F")
        raw, filtered = powers(x, [(0, 2, b, b * 2), (2, 4, b, None)])
        np.testing.assert_allclose(raw, filtered)
        raw, filtered = powers(x, [(0, 2, b, b * 0), (2, 4, b, None)])
        self.assertTrue(np.all(filtered <= raw))
        self.assertEqual(filtered[:, :2].max(), 0)
        np.testing.assert_allclose(raw[:, 2:], filtered[:, 2:])
