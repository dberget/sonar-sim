import unittest

import numpy as np

from sim_motion import doppler
from simultaneous import BIN, Rig, Z, cross, kernels, options, paths, signals, spectra
from waves import DF, FS, PASS


class Coded(unittest.TestCase):
    def test_budget(self):
        for rig in [*options(), Rig("relay", 80)]:
            ref, energy = spectra("B", rig.code, rig.height, 0, 40, rig.pings)
            self.assertEqual(len(ref), len(signals(rig.code)))
            self.assertAlmostEqual(energy, 8, places=6)

    def test_physical_sum(self):
        for code in ["opposed", "overlap", "golay", "split", "triple", "relay"]:
            ref, _ = spectra("B", code, 5, 0, 40)
            for j in range(5):
                # Orthogonal filter bank must preserve the energy of a coherent sum.
                x = ref[:, BIN == j].sum(0)
                k = kernels(ref, j)
                self.assertAlmostEqual(
                    np.linalg.norm(k[:, :, 0].sum(1)) ** 2 / (5 * np.vdot(x, x).real),
                    1,
                    places=5,
                )

    def test_delay(self):
        ref, _ = spectra("B", "linear", 5, 0, 40)
        k = kernels(ref, 1)[0, 0]
        expected = abs(ref[0]) ** 2 * (BIN == 1)
        for lag in [-37, 0, 23]:
            np.testing.assert_allclose(
                k[lag] / k[0],
                np.sum(expected * np.exp(-2j * np.pi * DF * lag / FS)) / expected.sum(),
                atol=1e-6,
            )
        np.testing.assert_allclose(doppler(ref[0], 0), ref[0, PASS], atol=1e-9)

    def test_broadside(self):
        a = np.deg2rad(np.array([20.0]))
        np.testing.assert_allclose(
            paths(Rig(), 40, a, Z, 0.04), paths(Rig(), 40, a, Z, -0.04)
        )

    def test_leakage(self):
        low = cross(spectra("A", "split", 5, 0, 40)[0])[1]
        full = cross(spectra("A", "opposed", 5, 0, 40)[0])[1]
        self.assertLess(low, full - 15)
