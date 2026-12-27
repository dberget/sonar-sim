import unittest

import numpy as np

from flash import CODES, TIME, K, delta, estimate, freq, limiter, pulse, steer, txmix
from lake_strip import C


class Flash(unittest.TestCase):
    def test_energy(self):
        self.assertGreater(min(np.diff(TIME)), 2 * 41 / C + 0.001)
        for mode, (codes, energy) in CODES.items():
            self.assertAlmostEqual(sum(energy), 8)
            for i, code in enumerate(codes):
                self.assertTrue(np.all(np.isfinite(pulse(code))))
                a, b = txmix(mode, i, 0.06, freq)
                np.testing.assert_allclose(abs(a) ** 2 + abs(b) ** 2, 1, atol=1e-6)

    def test_null(self):
        for v in [-0.08, 0.005, 0.12]:
            a, b = txmix("null", 2, v, freq)
            field = a * np.exp(-K * freq * delta(-0.04, v)) + b * np.exp(
                -K * freq * delta(0.04, v)
            )
            self.assertLess(abs(field).max(), 1e-8)

    def test_estimate(self):
        for v in [-0.08, 0.005, 0.12]:
            data = steer(freq, np.asarray(v)) * pulse("linear")[:, None]
            self.assertAlmostEqual(estimate(data), v, places=6)

    def test_limiter(self):
        y = steer(freq, np.asarray(0.1))
        x, clip = limiter(y, 1e4)
        np.testing.assert_allclose(x, y, atol=1e-5)
        self.assertEqual(clip, 0)
        x, clip = limiter(y, 0.25)
        self.assertGreater(clip, 0)
        self.assertLessEqual(
            abs(np.fft.ifft(x[np.argsort(freq)], axis=0, norm="ortho")).max(), 0.25001
        )
