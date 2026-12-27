import unittest

import numpy as np

from multifocus import make_fit, phases
from sunfit468 import wave
from sunflower468 import geometry


class ApertureTests(unittest.TestCase):
    def test_registered_focus(self):
        rs = 28 + np.arange(120) * 0.025
        arr = geometry("180x32@224")
        f = phases(rs, arr)
        np.testing.assert_allclose(abs(f), 1, atol=2e-7)
        refs = [wave(arr, r, 6.0, 0.0) * f[:, i] for i, r in enumerate(rs)]
        refs = np.asarray(refs)
        np.testing.assert_allclose(
            refs / abs(refs), np.tile(refs[0] / abs(refs[0]), (len(rs), 1)), atol=1e-5
        )

    def test_count_and_clearance(self):
        for n in [64, 96, 128, 192, 208, 224, 256, 384, 768]:
            arr = geometry(f"180x32@{n}")
            self.assertEqual(arr.shape, (n, 3))
            xy = arr[:, [0, 2]] * np.array([1000, 1000 * np.sqrt(2)])
            gap = abs(xy[:, None] - xy[None, :]) / [3.5, 0.7]
            self.assertGreater(gap.max(2)[np.triu_indices(n, 1)].min(), 1)

    def test_dual(self):
        rs = 28 + np.arange(120) * 0.025
        arr = geometry("180x32@224")
        fit = make_fit(rs, arr, "dual")
        self.assertEqual(fit.mat.shape[1], 224)
        self.assertEqual(
            fit.mat.shape[0], 2 * make_fit(rs, arr, "standard").mat.shape[0]
        )
        self.assertFalse(any(d for i, a, d in fit.run(np.zeros((224, 120), dtype="F"))))


class TemporalTests(unittest.TestCase):
    def test_rotating_support(self):
        from alternating import fuse

        previous = np.array([[30.0, 6.0, 4.0, 0.35, 5.0]])
        now = np.array(
            [
                [30.0, 6.0, 0.0, 0.0, 0.0],
                [30.2, 6.0, 0.0, 0.0, 0.0],
                [30.0, 6.0, 4.0, 0.0, 0.0],
                [30.0, 7.0, 0.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_allclose(fuse(previous, now)[:, 3], [0.35, 0, 0, 0])
        self.assertFalse(now[:, 3].any())
