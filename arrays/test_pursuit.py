import unittest

import numpy as np

from lake_strip import DF, I, K, book, propagate, scene
from ping_train import schedules
from pursuit import Head, bank, correlate, gates, layout
from simultaneous import kernels, spectra


class SearchTests(unittest.TestCase):
    def test_complex(self):
        rng = np.random.default_rng(433)
        a, b = [
            rng.normal(size=(5, 4, 8)) + 1j * rng.normal(size=(5, 4, 8))
            for _ in range(2)
        ]
        np.testing.assert_allclose(
            correlate(a, b), a @ b.conj().transpose(0, 2, 1), atol=4e-6
        )

    def test_subbursts(self):
        for pattern in ("full", "regular", "jitter"):
            self.assertAlmostEqual(bank(Head(mode=pattern), 0)[1], 8)
            if pattern != "full":
                self.assertAlmostEqual(sum(t for _, t in gates(pattern)), 0.66)
        for _, t in schedules():
            self.assertGreaterEqual(np.diff(t).min(), 0.056)
            self.assertAlmostEqual(t[-1], 0.32)

    def test_pitch(self):
        for n in [8, 12, 16, 20, 24]:
            self.assertGreaterEqual(min(np.diff(layout(n))), 0.0035)

    def test_doppler_zero(self):
        refs, _ = spectra("B", "opposed", 5, 0, 40)
        for j, k in enumerate(bank(Head(), 0)[0]):
            np.testing.assert_allclose(k, kernels(refs, j), atol=2e-6)

    def test_unknown_range(self):
        for code in ("linear", "opposed", "pri", "relay", "isolated"):
            _, s = book(code)
            np.testing.assert_allclose((abs(s) ** 2).sum((0, 2)), 1, atol=3e-6)
            # Raw matched field from a known delay must peak at the right bin.
            from lake_strip import ft, lags

            for r in [-0.065, 0.11]:
                signal = s[:, 60, :] * np.exp(-2 * K * r * DF[I, None])
                field = (signal * s[:, 60, :].conj()).sum(1) @ ft
                self.assertAlmostEqual(lags[abs(field).argmax()], r)

    def test_mirror(self):
        data = scene(81002, "rock")
        direct = propagate(data, 0, 0, False)
        refl = propagate(data, 0, 0, True)
        self.assertGreater(np.linalg.norm(refl - direct), 0)
        self.assertTrue(np.all(np.isfinite(refl)))
